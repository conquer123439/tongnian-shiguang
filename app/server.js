const http = require("node:http");
const fs = require("node:fs");
const fsp = require("node:fs/promises");
const path = require("node:path");
const crypto = require("node:crypto");

loadEnvFile();

const ROOT = __dirname;
const GENERATED_DIR = path.join(ROOT, "generated");
const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || "127.0.0.1";

const hasOpenAIKey = Boolean(process.env.IMAGE_API_KEY && process.env.IMAGE_API_URL);
const PROVIDER = (process.env.IMAGE_PROVIDER || (hasOpenAIKey ? "openai" : "pollinations")).toLowerCase();
const POLLINATIONS_MODEL = process.env.POLLINATIONS_MODEL || "flux";
const POLLINATIONS_WIDTH = Number(process.env.POLLINATIONS_WIDTH || 1280);
const POLLINATIONS_HEIGHT = Number(process.env.POLLINATIONS_HEIGHT || 720);
const IMAGE_MODEL = process.env.IMAGE_MODEL || "gpt-image-1";
const IMAGE_SIZE = process.env.IMAGE_SIZE || "1536x1024";
const GENERATION_TIMEOUT_MS = Number(process.env.GENERATION_TIMEOUT_MS || 120000);

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".gif": "image/gif",
  ".svg": "image/svg+xml",
};

const rateBuckets = new Map();
const RATE_LIMIT_MAX = 8;
const RATE_WINDOW_MS = 60000;

function loadEnvFile() {
  const envPath = path.join(__dirname, ".env");
  if (!fs.existsSync(envPath)) return;

  const text = fs.readFileSync(envPath, "utf8");
  for (const line of text.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;

    const eq = trimmed.indexOf("=");
    if (eq < 1) continue;

    const key = trimmed.slice(0, eq).trim();
    let value = trimmed.slice(eq + 1).trim();
    if ((value.startsWith('"') && value.endsWith('"')) ||
        (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1);
    }

    if (process.env[key] === undefined) {
      process.env[key] = value;
    }
  }
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
  });
  res.end(body);
}

function cleanText(value, maxLength) {
  return String(value == null ? "" : value)
    .replace(/[\u0000-\u001f\u007f]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, maxLength);
}

function buildPrompt({ age, activity, childhood, detail }) {
  const sceneDescriptions = {
    "西瓜，风扇，老房子": "an old traditional Chinese house with a tiled roof in the background; in the foreground a wooden table with a big slice of red watermelon and a vintage electric fan; a large green tree and warm summer afternoon sunlight",
    "野花，公园，放风筝": "a red and yellow diamond kite flying high in a bright blue sky above a sunny spring park; a happy child holding the kite string on a green lawn, wildflowers in the foreground and trees in the distance",
    "落叶，中秋，看月亮": "a huge glowing full moon in the night sky, falling orange autumn leaves, a family sitting on a bench seen from behind, mooncakes and tea on a small table, a red lantern, warm Mid-Autumn Festival night",
    "雪花，雪人，好朋友": "a cheerful snowman wearing a red scarf beside two children holding hands in a snowy field; falling snowflakes, snow-covered pine trees and a cottage with warm glowing windows at winter dusk",
  };

  const scene = sceneDescriptions[childhood] ||
    ("a warm childhood memory inspired by: " + childhood);
  const parts = [
    "A warm, nostalgic, heartwarming children's picture book illustration",
    scene,
  ];

  if (age) parts.push("the main character is about " + age + " years old");
  if (activity) parts.push("the person's present life: " + activity);
  if (detail) parts.push("additional childhood memory detail from the user: " + detail);

  parts.push(
    "soft natural light, gentle colors, cozy atmosphere, 16:9 landscape composition, high quality illustration",
    "no text, no letters, no logos, no watermark"
  );

  return parts.join(". ");
}

function contentTypeToExtension(contentType) {
  const type = String(contentType || "").toLowerCase();
  if (type.includes("image/png")) return ".png";
  if (type.includes("image/webp")) return ".webp";
  if (type.includes("image/gif")) return ".gif";
  return ".jpg";
}

async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function generateWithOpenAI(prompt) {
  const response = await fetchWithTimeout(process.env.IMAGE_API_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Authorization": "Bearer " + process.env.IMAGE_API_KEY,
    },
    body: JSON.stringify({
      model: IMAGE_MODEL,
      prompt: prompt,
      n: 1,
      size: IMAGE_SIZE,
    }),
  }, GENERATION_TIMEOUT_MS);

  if (!response.ok) {
    throw new Error("图片接口返回状态 " + response.status);
  }

  const data = await response.json();
  const item = data && data.data && data.data[0];
  if (!item) throw new Error("图片接口没有返回图片");

  if (item.b64_json) {
    const base64 = String(item.b64_json).replace(/^data:image\/[^;]+;base64,/, "");
    return {
      buffer: Buffer.from(base64, "base64"),
      contentType: "image/png",
    };
  }

  if (item.url) {
    const imageResponse = await fetchWithTimeout(item.url, {}, GENERATION_TIMEOUT_MS);
    if (!imageResponse.ok) throw new Error("下载生成图片失败");
    return {
      buffer: Buffer.from(await imageResponse.arrayBuffer()),
      contentType: imageResponse.headers.get("content-type") || "image/jpeg",
    };
  }

  throw new Error("图片接口没有返回可用的图片");
}

async function generateWithPollinations(prompt, seed) {
  const url = "https://image.pollinations.ai/prompt/" + encodeURIComponent(prompt) +
    "?width=" + POLLINATIONS_WIDTH +
    "&height=" + POLLINATIONS_HEIGHT +
    "&model=" + encodeURIComponent(POLLINATIONS_MODEL) +
    "&nologo=true&seed=" + encodeURIComponent(seed);

  const headers = { "User-Agent": "childhood-web/1.0" };
  if (process.env.POLLINATIONS_API_KEY) {
    headers.Authorization = "Bearer " + process.env.POLLINATIONS_API_KEY;
  }

  let lastError = new Error("Pollinations 没有返回图片");

  for (let attempt = 0; attempt < 3; attempt++) {
    const response = await fetchWithTimeout(url, { headers }, GENERATION_TIMEOUT_MS);

    if (response.ok) {
      const contentType = response.headers.get("content-type") || "";
      if (!contentType.startsWith("image/")) {
        lastError = new Error("Pollinations 没有返回图片");
      } else {
        return {
          buffer: Buffer.from(await response.arrayBuffer()),
          contentType: contentType,
        };
      }
    } else {
      let message = "";
      try {
        const text = await response.text();
        try {
          const data = JSON.parse(text);
          message = data && data.error && data.error.message ? data.error.message : text;
        } catch {
          message = text;
        }
      } catch {
        // ignore response body errors
      }

      lastError = new Error("Pollinations 返回状态 " + response.status + (message ? "：" + message : ""));

      let waitMs = response.status === 503 ? 3000 : 4000;
      const retryMatch = message.match(/Retry after\s+(\d+)\s*s/i);
      if (retryMatch) {
        waitMs = Math.min(60000, Number(retryMatch[1]) * 1000 + 1000);
      }
      if (attempt < 2) {
        await new Promise((resolve) => setTimeout(resolve, waitMs));
        continue;
      }
    }
  }

  throw lastError;
}

async function findCachedImage(hash) {
  for (const ext of [".png", ".jpg", ".webp", ".gif"]) {
    const filename = hash + ext;
    const filePath = path.join(GENERATED_DIR, filename);
    try {
      const stat = await fsp.stat(filePath);
      if (stat.isFile() && stat.size > 0) return filename;
    } catch {
      // try next extension
    }
  }
  return null;
}

async function generateImage(answers) {
  const prompt = buildPrompt(answers);
  const provider = PROVIDER === "openai" ? "openai" : "pollinations";
  const cacheKey = crypto.createHash("sha256")
    .update(provider + "|" + (provider === "openai" ? IMAGE_MODEL : POLLINATIONS_MODEL) + "|" + prompt)
    .digest("hex");
  const cached = await findCachedImage(cacheKey);
  if (cached) {
    return { imageUrl: "/generated/" + cached, provider, cached: true };
  }

  const generated = provider === "openai"
    ? await generateWithOpenAI(prompt)
    : await generateWithPollinations(prompt, cacheKey.slice(0, 8));

  await fsp.mkdir(GENERATED_DIR, { recursive: true });
  const filename = cacheKey + contentTypeToExtension(generated.contentType);
  await fsp.writeFile(path.join(GENERATED_DIR, filename), generated.buffer);
  return { imageUrl: "/generated/" + filename, provider, cached: false };
}

function readJsonBody(req, maxBytes = 10000) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let tooLarge = false;

    req.on("data", (chunk) => {
      size += chunk.length;
      if (size > maxBytes) {
        tooLarge = true;
        return;
      }
      chunks.push(chunk);
    });

    req.on("end", () => {
      if (tooLarge) {
        reject(new Error("请求内容过大"));
        return;
      }
      try {
        const text = Buffer.concat(chunks).toString("utf8");
        resolve(JSON.parse(text || "{}"));
      } catch {
        reject(new Error("请求内容不是有效的 JSON"));
      }
    });

    req.on("error", reject);
  });
}

function isRateLimited(ip) {
  const now = Date.now();
  const previous = rateBuckets.get(ip) || [];
  const recent = previous.filter((time) => now - time < RATE_WINDOW_MS);

  if (recent.length >= RATE_LIMIT_MAX) {
    rateBuckets.set(ip, recent);
    return true;
  }

  recent.push(now);
  rateBuckets.set(ip, recent);

  if (rateBuckets.size > 5000) rateBuckets.clear();
  return false;
}

function resolveStaticFile(pathname) {
  let decoded;
  try {
    decoded = decodeURIComponent(pathname);
  } catch {
    return null;
  }

  if (decoded === "/" || decoded === "/index.html") {
    return { filePath: path.join(ROOT, "index.html"), contentType: MIME_TYPES[".html"] };
  }

  const match = decoded.match(/^\/(images|generated)\/([A-Za-z0-9._-]+)$/);
  if (!match) return null;

  const directory = match[1];
  const filename = match[2];
  const ext = path.extname(filename).toLowerCase();
  if (!MIME_TYPES[ext] || ext === ".html") return null;

  return {
    filePath: path.join(ROOT, directory, filename),
    contentType: MIME_TYPES[ext],
  };
}

async function serveStatic(req, res, pathname) {
  if (req.method !== "GET" && req.method !== "HEAD") {
    res.writeHead(405, { "Allow": "GET, HEAD" });
    res.end("Method Not Allowed");
    return;
  }

  const target = resolveStaticFile(pathname);
  if (!target) {
    res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Not Found");
    return;
  }

  try {
    const stat = await fsp.stat(target.filePath);
    if (!stat.isFile()) throw new Error("not a file");

    res.writeHead(200, {
      "Content-Type": target.contentType,
      "Content-Length": stat.size,
      "Cache-Control": pathname.startsWith("/generated/")
        ? "public, max-age=3600"
        : "no-cache",
      "X-Content-Type-Options": "nosniff",
    });

    if (req.method === "HEAD") {
      res.end();
      return;
    }

    fs.createReadStream(target.filePath).pipe(res);
  } catch {
    res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Not Found");
  }
}

const server = http.createServer(async (req, res) => {
  let pathname;
  try {
    pathname = new URL(req.url, "http://localhost").pathname;
  } catch {
    res.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
    res.end("Bad Request");
    return;
  }

  if (pathname === "/api/health") {
    if (req.method !== "GET") {
      sendJson(res, 405, { ok: false, error: "只支持 GET 请求" });
      return;
    }

    sendJson(res, 200, {
      ok: true,
      provider: PROVIDER === "openai" ? "openai" : "pollinations",
      model: PROVIDER === "openai" ? IMAGE_MODEL : POLLINATIONS_MODEL,
    });
    return;
  }

  if (pathname === "/api/generate-image") {
    if (req.method !== "POST") {
      sendJson(res, 405, { ok: false, error: "只支持 POST 请求" });
      return;
    }

    const ip = req.socket.remoteAddress || "local";
    if (isRateLimited(ip)) {
      sendJson(res, 429, { ok: false, error: "请求太频繁，请稍后再试" });
      return;
    }

    if (PROVIDER === "openai" && !hasOpenAIKey) {
      sendJson(res, 500, { ok: false, error: "没有配置图片接口密钥" });
      return;
    }

    try {
      const body = await readJsonBody(req);
      const answers = {
        age: cleanText(body.age, 12),
        activity: cleanText(body.activity, 120),
        childhood: cleanText(body.childhood, 80),
        detail: cleanText(body.detail, 160),
      };

      if (!answers.childhood) {
        sendJson(res, 400, { ok: false, error: "缺少童年回忆选项" });
        return;
      }

      const generated = await generateImage(answers);
      sendJson(res, 200, { ok: true, ...generated });
    } catch (error) {
      console.error("图片生成失败：", error && error.message ? error.message : error);
      sendJson(res, 502, { ok: false, error: "图片生成失败，请使用备用图片" });
    }
    return;
  }

  await serveStatic(req, res, pathname);
});

fsp.mkdir(GENERATED_DIR, { recursive: true }).then(() => {
  server.listen(PORT, HOST, () => {
    console.log("网页已启动：http://localhost:" + PORT);
    console.log("图片生成服务：" + (PROVIDER === "openai" ? "OpenAI 兼容接口" : "Pollinations"));
  });
});

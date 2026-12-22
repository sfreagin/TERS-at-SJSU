import { appendFileSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright";

// Labels that mean "this app is asleep, click to start it."
// Streamlit Community Cloud uses the first pattern. Add a pattern here when
// a later host shows a different wake button.
const WAKE_BUTTONS = [/yes,\s*get this app back up/i];

const SIGNAL_TIMEOUT_MS = 20_000;
const BOOT_TIMEOUT_MS = 180_000;
const HOLD_MS = 15_000;

const scriptDir = dirname(fileURLToPath(import.meta.url));

function appUrls() {
  const text = readFileSync(join(scriptDir, "streamlit-apps.txt"), "utf8");
  return text
    .split(/\r?\n/)
    .map((line) => line.replace(/#.*$/, "").trim())
    .filter((line) => /^https?:\/\//i.test(line));
}

async function buttonVisible(page) {
  for (const pattern of WAKE_BUTTONS) {
    const button = page.getByRole("button", { name: pattern });
    if (await button.count()) return button.first();
  }
  return null;
}

function trackStream(page) {
  const state = { open: false };
  page.on("websocket", (socket) => {
    if (socket.url().includes("_stcore/stream")) state.open = true;
  });
  return state;
}

async function streamlitVisible(page) {
  for (const frame of page.frames()) {
    const count = await frame.locator('[data-testid="stApp"]').count().catch(() => 0);
    if (count > 0) return true;
  }
  return false;
}

async function appIsUp(page, stream) {
  if (stream.open) return true;
  return streamlitVisible(page);
}

async function missingApp(page) {
  const title = await page.title().catch(() => "");
  if (/not found/i.test(title)) return true;
  const heading = page.getByRole("heading", {
    name: /do not have access to this app or it does not exist/i,
  });
  return (await heading.count()) > 0;
}

async function visit(page, url) {
  const stream = trackStream(page);
  await page.goto(url, { waitUntil: "domcontentloaded", timeout: 120_000 });

  const signalDeadline = Date.now() + SIGNAL_TIMEOUT_MS;
  let sleeping = null;
  while (Date.now() < signalDeadline) {
    if (await missingApp(page)) {
      throw new Error("Streamlit says this app is missing or private");
    }
    sleeping = await buttonVisible(page);
    if (sleeping || (await appIsUp(page, stream))) break;
    await page.waitForTimeout(1_000);
  }

  let result = "awake";
  if (sleeping) {
    result = "woken";
    await sleeping.click();
  }

  const bootDeadline = Date.now() + BOOT_TIMEOUT_MS;
  while (Date.now() < bootDeadline) {
    if (await missingApp(page)) {
      throw new Error("Streamlit says this app is missing or private");
    }
    if (await appIsUp(page, stream)) {
      await page.waitForTimeout(HOLD_MS);
      return result;
    }
    await page.waitForTimeout(5_000);
  }

  const title = await page.title().catch(() => "");
  throw new Error(`did not come up${title ? ` (page title: ${title})` : ""}`);
}

function writeSummary(rows) {
  const lines = [
    "| App | Result |",
    "| --- | --- |",
    ...rows.map((row) => `| ${row.url} | ${row.result} |`),
    "",
  ];
  const text = lines.join("\n");
  console.log(text);
  if (process.env.GITHUB_STEP_SUMMARY) {
    appendFileSync(process.env.GITHUB_STEP_SUMMARY, text);
  }
}

const urls = appUrls();
if (urls.length === 0) {
  console.error("No URLs in streamlit-apps.txt");
  process.exit(1);
}

const browser = await chromium.launch({ headless: true });
const rows = [];
try {
  for (const url of urls) {
    const page = await browser.newPage();
    try {
      const result = await visit(page, url);
      console.log(`${result.toUpperCase()} ${url}`);
      rows.push({ url, result });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      console.error(`FAILED ${url} — ${message}`);
      rows.push({ url, result: `failed: ${message}` });
    } finally {
      await page.close();
    }
  }
} finally {
  await browser.close();
}

writeSummary(rows);
if (rows.some((row) => row.result.startsWith("failed"))) process.exit(1);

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
    .split("\n")
    .map((line) => line.replace(/#.*$/, "").trim())
    .filter(Boolean);
}

async function buttonVisible(page) {
  for (const pattern of WAKE_BUTTONS) {
    const button = page.getByRole("button", { name: pattern });
    if (await button.count()) return button.first();
  }
  return null;
}

async function appIsUp(page, url) {
  if (await page.locator('[data-testid="stApp"]').count()) return true;
  const healthUrl = `${url.replace(/\/$/, "")}/~/+/_stcore/health`;
  try {
    const response = await page.request.get(healthUrl, { timeout: 15_000 });
    const body = (await response.text()).toLowerCase();
    return response.status() === 200 && body.includes("ok");
  } catch {
    return false;
  }
}

async function visit(page, url) {
  await page.goto(url, { waitUntil: "domcontentloaded", timeout: 120_000 });

  const signalDeadline = Date.now() + SIGNAL_TIMEOUT_MS;
  let sleeping = null;
  while (Date.now() < signalDeadline) {
    sleeping = await buttonVisible(page);
    if (sleeping || (await appIsUp(page, url))) break;
    await page.waitForTimeout(1_000);
  }

  let result = "awake";
  if (sleeping) {
    result = "woken";
    await sleeping.click();
  }

  const bootDeadline = Date.now() + BOOT_TIMEOUT_MS;
  while (Date.now() < bootDeadline) {
    if (await appIsUp(page, url)) {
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

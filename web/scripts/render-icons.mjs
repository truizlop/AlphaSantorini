import { mkdir, readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const svg = await readFile(new URL("./app-icon.svg", import.meta.url), "utf8");
const icons = new URL("../public/icons/", import.meta.url);
await mkdir(icons, { recursive: true });

// Chrome exports the fully painted viewport as RGB, without an alpha channel.
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({ viewport: { width: 800, height: 800 } });
  await page.setContent(`<style>body{margin:0}svg{display:block}</style>${svg}`);
  const artwork = page.locator("svg");
  for (const [file, size] of [
    ["apple-touch-icon", 180], ["icon-192", 192], ["icon-512", 512], ["maskable-512", 512],
  ]) {
    if (file === "maskable-512") {
      // The longest radius, including the shadow, is 280 SVG units.
      // Keep it inside the 204.8-unit safe radius and bleed the sea to the edge.
      await page.locator("#emblem").evaluate(g =>
        g.setAttribute("transform", "translate(256 256) scale(.72) translate(-256 -256)"));
    }
    // Keep the browser viewport above Chrome's minimum window size, even
    // for the small icons. Rasterize just the square SVG, never the window.
    await artwork.evaluate((element, size) => {
      element.setAttribute("width", String(size));
      element.setAttribute("height", String(size));
    }, size);
    await artwork.screenshot({ path: fileURLToPath(new URL(file + ".png", icons)) });
  }

  // Browser tab icons use the simplified artwork in public/favicon.svg, which
  // stays legible at 16-48 px. Keep its rounded corners transparent.
  const favicon = await readFile(new URL("../public/favicon.svg", import.meta.url), "utf8");
  await page.setContent(`<style>html,body{margin:0;background:transparent}svg{display:block}</style>${favicon}`);
  const tab = page.locator("svg");
  for (const size of [32, 48]) {
    await tab.evaluate((element, size) => {
      element.setAttribute("width", String(size));
      element.setAttribute("height", String(size));
    }, size);
    await tab.screenshot({ path: fileURLToPath(new URL(`favicon-${size}.png`, icons)), omitBackground: true });
  }
} finally {
  await browser.close();
}

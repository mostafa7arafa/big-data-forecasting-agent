// Workspace shell (Plan W2 Task 4): theme before first paint, the theme toggle,
// drawers below 1100px. Writes 1440x900 captures of both themes to
// test-results/shell/ for review by eye (no goldens for the shell yet).
import { expect, test } from "@playwright/test";

for (const theme of ["light", "night"] as const) {
  test(`shell at 1440x900, ${theme}`, async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.emulateMedia({ colorScheme: theme === "night" ? "dark" : "light" });
    await page.goto("/");
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    await expect(page.getByRole("heading", { name: "Threads" })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Run trace" })).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    const fonts = await page.evaluate(() => document.fonts.check('600 14px "Public Sans"'));
    expect(fonts).toBe(true);
    await page.screenshot({ path: `test-results/shell/index-${theme}.png` });
  });
}

test("the stored theme is on <html> before the app's scripts run", async ({ page }) => {
  // Block the app bundle: only the inline head script can set data-theme.
  await page.route("**/_nuxt/**/*.js", (route) => route.abort());
  await page.addInitScript(() => localStorage.setItem("analyst.theme", "night"));
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "night");
  expect(await page.evaluate(() => getComputedStyle(document.body).backgroundColor)).toBe("rgb(16, 21, 28)");
});

test("the theme toggle flips the sheet and remembers it", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "light" });
  await page.goto("/");
  const paper = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  const light = await paper();
  await page.getByRole("button", { name: "Night" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "night");
  expect(await paper()).not.toBe(light);
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "night");
  await expect(page.getByRole("button", { name: "Night" })).toHaveAttribute("aria-pressed", "true");
});

test("below 1100px the rail and the trace are drawers opened from the top bar", async ({ page }) => {
  await page.setViewportSize({ width: 1024, height: 768 });
  await page.goto("/");
  const rail = page.locator("#thread-rail");
  const trace = page.locator("#run-trace");
  await expect(rail).toBeHidden();
  await expect(trace).toBeHidden();

  const threads = page.getByRole("button", { name: "Threads" });
  await threads.click();
  await expect(threads).toHaveAttribute("aria-expanded", "true");
  await expect(rail).toBeVisible();
  await page.screenshot({ path: "test-results/shell/index-1024-rail.png", animations: "disabled" });
  await page.keyboard.press("Escape");
  await expect(rail).toBeHidden();
  await expect(threads).toBeFocused();

  await page.getByRole("button", { name: "Trace" }).click();
  await expect(trace).toBeVisible();
  await expect(page.getByRole("heading", { name: "Run trace" })).toBeVisible();
  await page.screenshot({ path: "test-results/shell/index-1024-trace.png", animations: "disabled" });

  const scroll = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(scroll).toBeLessThanOrEqual(0);
});

test("the first Tab stop is a skip link that moves focus to the question box", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Threads" })).toBeVisible();
  await page.keyboard.press("Tab");
  const skip = page.getByRole("link", { name: "Skip to the question box" });
  await expect(skip).toBeFocused();
  await expect(skip).toBeInViewport();
  await page.keyboard.press("Enter");
  await expect(page.locator("#composer-input")).toBeFocused();
});

test("/lab/charts shows a frame per kind in both themes", async ({ page }) => {
  await page.goto("/lab/charts");
  const kinds = ["line", "area", "forecast_fan", "bar", "heatmap", "map", "histogram", "box", "scatter", "kpi", "small_multiples"];
  for (const t of ["light", "night"]) {
    for (const k of kinds) await expect(page.locator(`section[data-theme="${t}"] .lab-charts__frame[data-kind="${k}"]`)).toHaveCount(1);
  }
});

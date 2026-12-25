// Chat fixture goldens (Plan W3a Task 6, step 1): /lab/chat?case=...&theme=...
// renders the real chat and trace components from deterministic fixture turns built
// through turnsFrom(). Goldens live under tests/e2e/__screenshots__/chat.spec.ts/.
// Deterministic: fixed viewport and timezone, Public Sans loaded before capture,
// reduced motion (Swarm draws its static pose and PlanList pulse stops), animations
// and caret off.
import { expect, test, type Page } from "@playwright/test";
import { LAB_OFF_URL } from "../../playwright.config";

test.use({ timezoneId: "America/Los_Angeles" });

const CASES = ["formatted", "question", "running", "partial", "continued"] as const;
const THEMES = ["light", "night"] as const;
const NARROW_CASES = ["question", "continued"] as const;

async function openChatCase(
  page: Page,
  caseName: (typeof CASES)[number],
  theme: (typeof THEMES)[number],
  viewport: { width: number; height: number },
  errors: string[],
) {
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.setViewportSize(viewport);
  await page.emulateMedia({
    reducedMotion: "reduce",
    colorScheme: theme === "night" ? "dark" : "light",
  });
  await page.goto(`/lab/chat?case=${caseName}&theme=${theme}`);
  const frame = page.getByTestId("lab-chat-frame");
  await expect(frame).toBeVisible();
  await expect(frame).toHaveAttribute("data-case", caseName);
  await expect(frame).toHaveAttribute("data-theme", theme);
  await expect(frame).toContainText("illustrative data");
  // Load Public Sans faces explicitly so text and canvas metrics settle before capture.
  await page.evaluate(() =>
    Promise.all(
      ['400 14px "Public Sans"', '600 14px "Public Sans"', '400 15.5px "Public Sans"', '600 12px "Public Sans"'].map((f) =>
        document.fonts.load(f),
      ),
    ),
  );
  expect(
    await page.evaluate(
      () => document.fonts.check('400 14px "Public Sans"') && document.fonts.check('600 14px "Public Sans"'),
    ),
  ).toBe(true);
  // Let the static Swarm canvas paint settle.
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  return frame;
}

for (const caseName of CASES) {
  for (const theme of THEMES) {
    test(`chat fixture: ${caseName} (${theme})`, async ({ page }) => {
      const errors: string[] = [];
      const frame = await openChatCase(page, caseName, theme, { width: 1280, height: 800 }, errors);
      await expect(frame).toHaveScreenshot(`${caseName}-${theme}.png`);
      expect(errors).toEqual([]);
    });
  }
}

for (const caseName of NARROW_CASES) {
  test(`chat fixture at 400px: ${caseName} (night, no horizontal scroll)`, async ({ page }) => {
    const errors: string[] = [];
    const frame = await openChatCase(page, caseName, "night", { width: 400, height: 800 }, errors);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);
    await expect(frame).toHaveScreenshot(`${caseName}-night-400.png`);
    expect(errors).toEqual([]);
  });
}

test("chat lab page is disabled without NUXT_PUBLIC_LAB", async ({ page }) => {
  await page.goto(`${LAB_OFF_URL}/lab/chat?case=formatted&theme=light`);
  await expect(page.getByTestId("lab-disabled")).toContainText("Lab disabled");
  await expect(page.getByTestId("lab-chat-frame")).toHaveCount(0);
});

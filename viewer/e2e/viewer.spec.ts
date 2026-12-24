import { expect, test, type Locator, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { strFromU8, unzipSync } from "fflate";

const fixture = fileURLToPath(
  new URL("./fixtures/renewal.jsonl", import.meta.url),
);

// A finished one-generation run with the given parameters, loaded through
// the file input.
async function loadSyntheticRun(
  page: Page,
  names: string[],
  count: number,
  params: (i: number) => number[],
) {
  const particles = Array.from({ length: count }, (_, i) => ({
    params: params(i),
    weight: 1 / count,
    distance: 0,
    seed: String(i),
  }));
  const stats = {
    tolerance: null,
    accepted: count,
    attempts: count,
    acceptance_ratio: 1,
    ess: count,
    perplexity: count,
    duration_seconds: 0,
  };
  const lines = [
    {
      type: "run_started",
      version: 1,
      id: "pairs",
      n_particles: count,
      n_generations: 1,
      quantiles: null,
      params: names.map((name) => ({ name, kind: "real" })),
      observed: null,
    },
    { type: "generation_started", generation: 0, tolerance: null },
    {
      type: "generation_completed",
      generation: 0,
      stats,
      particles,
      trajectories: [],
    },
    { type: "run_finished", generations: 1 },
  ];
  await page.goto("/");
  await page.getByLabel("Load run.jsonl").setInputFiles({
    name: "pairs.jsonl",
    mimeType: "application/jsonl",
    buffer: Buffer.from(lines.map((l) => JSON.stringify(l)).join("\n")),
  });
  await expect(page.getByTestId("status")).toHaveText("Finished");
}

// The file input is the fallback for browsers without file handles, and the
// one way to hand the page a file from here, so most tests run without them.
test.describe("without file handles", () => {
  test.beforeEach(async ({ page }) => {
    await page.addInitScript(() => {
      delete (window as { showOpenFilePicker?: unknown }).showOpenFilePicker;
    });
  });

  test("loads a finished run from a file and renders every generation", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(page.getByTestId("status")).toHaveText("No run loaded");

    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);

    await expect(page.getByTestId("status")).toHaveText("Finished");
    await expect(page.getByTestId("run-id")).toHaveText("renewal");
    await expect(page.locator(".gen-table tbody tr")).toHaveCount(5);
    await expect(page.locator(".gen-table tbody tr").first()).toContainText(
      "∞",
    );

    await expect(page.getByTestId("live")).toHaveCount(0);
    // Target data sits on its own tab: a chart per observed series and one
    // table with a column each. The fixture's run scores two series.
    const target = page.getByTestId("target");
    await expect(target).toBeHidden();
    await page.getByRole("tab", { name: "Target data" }).click();
    await expect(target).toContainText(
      "Symptomatic incidence: 42 observed points",
    );
    await expect(target).toContainText(
      "Cumulative symptomatic incidence: 42 observed points",
    );
    await expect(target.locator(".line-chart-wrapper")).toHaveCount(2);
    await expect(target.locator("thead")).toContainText(
      "Cumulative symptomatic incidence",
    );
    await expect(target.locator("tbody tr")).toHaveCount(42);
    await page.getByRole("tab", { name: "Calibration" }).click();
    await expect(page.getByTestId("trajectories")).toContainText("Gen 4");
    await expect(
      page
        .getByTestId("overlays")
        .locator(".line-chart-wrapper, .bar-chart-wrapper"),
    ).toHaveCount(2);
    const posteriors = page.getByTestId("posteriors");
    await expect(posteriors.locator("tbody tr")).toHaveCount(2);
    await expect(posteriors.locator("tbody tr").first()).toContainText("r0");
    await expect(posteriors.locator("thead")).toContainText("90% CI");
    await expect(posteriors.locator("thead")).toContainText("50% CI");
    await expect(posteriors.locator("thead")).toContainText("(prior in grey)");
    // Posterior values are blue, the prior under them grey.
    await expect(posteriors.locator("tbody .value").first()).toHaveCSS(
      "color",
      "rgb(37, 99, 235)",
    );
    // The series charts' settings sit under the Trajectories heading, and
    // the sidebar does not list the parameters.
    const settings = page
      .getByTestId("trajectories")
      .getByTestId("series-controls");
    await expect(page.getByTestId("series-controls")).toHaveCount(1);
    await expect(settings.getByLabel("Log scale")).toBeVisible();
    await expect(settings.getByLabel("Annotations")).toBeVisible();
    await expect(settings.getByTestId("time-axis")).toBeVisible();
    await expect(
      page.locator(".side-section").getByText("Parameters", { exact: true }),
    ).toHaveCount(0);
    await expect(posteriors.locator("tbody tr").first()).toContainText(" – ");
    // The priors are on their own tab, not repeated here.
    await expect(posteriors).not.toContainText("Exponential");
    // Priors sit on their own tab.
    await expect(page.getByTestId("priors")).toBeHidden();
    await page.getByRole("tab", { name: "Priors" }).click();
    await expect(page.getByTestId("priors")).toContainText(
      "DiscreteUniform(a = 1, b = 4)",
    );
    await page.getByRole("tab", { name: "Calibration" }).click();
    // Projections sit on their own tab.
    await expect(page.getByTestId("projections")).toBeHidden();
    await page.getByRole("tab", { name: "Projections" }).click();
    await expect(page.getByTestId("projections")).toBeVisible();
    await expect(page.getByTestId("projections")).toContainText("Baseline");
    await expect(page.getByTestId("projections")).toContainText(
      "200 particles",
    );
    // The held-out data is drawn on every projection chart.
    await expect(
      page.getByTestId("projections").locator(".line-chart-wrapper").first(),
    ).toContainText("Held-out data");
    await expect(page.getByTestId("trajectories")).toBeHidden();
    await page.getByRole("tab", { name: "Calibration" }).click();
    // Per generation shows the selected generation alone until asked for all.
    const cells = page.getByTestId("cells");
    await expect(cells.locator(".gen-cell")).toHaveCount(1);
    await expect(cells.locator(".gen-cell h4")).toContainText("Gen 4");
    await expect(cells.locator(".gen-cell")).toContainText(
      /median .*, mean .*, SD .*90% .* – .*, 50% .* – /,
    );
    await cells.getByRole("combobox", { name: "Generation" }).click();
    await page.getByRole("option", { name: "All generations" }).click();
    await expect(cells.locator(".gen-cell")).toHaveCount(5);

    // Only the panes scroll, never the page: nothing may escape them.
    expect(
      await page.evaluate(
        () => document.documentElement.scrollHeight - window.innerHeight,
      ),
    ).toBe(0);

    // Every column header has a hint icon that explains it on hover.
    const hints = page.locator(".gen-table th").getByRole("button", {
      name: "More info",
    });
    await expect(hints).toHaveCount(5);
    await hints.nth(3).hover();
    await expect(page.locator(".HintContent")).toContainText(
      "Effective sample size",
    );

    await page.locator(".gen-table tbody tr").nth(1).click();
    await expect(page.getByTestId("trajectories")).toContainText("Gen 1");
    await expect(cells.locator(".gen-cell")).toHaveCount(1);
    await expect(cells.locator(".gen-cell h4")).toContainText("Gen 1");
  });

  test("markers are drawn on the trajectory, target, and projection charts", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    // The fixture ends with a markers event: one labelled, one not. Both
    // are drawn on every series' chart.
    const trajectories = page.getByTestId("trajectories");
    await expect(trajectories.locator(".line-chart-wrapper")).toHaveCount(2);
    await expect(trajectories.locator(".line-chart-marker")).toHaveCount(4);
    await expect(
      trajectories.locator(".line-chart-wrapper").first(),
    ).toContainText("Last fitted day");

    await page.getByRole("tab", { name: "Target data" }).click();
    await expect(
      page.getByTestId("target").locator(".line-chart-marker"),
    ).toHaveCount(4);
    await page.getByRole("tab", { name: "Projections" }).click();
    const projections = page.getByTestId("projections");
    await expect(projections.locator(".line-chart-marker")).toHaveCount(
      2 * (await projections.locator(".line-chart-wrapper").count()),
    );
  });

  test("the Annotations toggle hides markers and target ranges everywhere", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const trajectories = page.getByTestId("trajectories");
    await expect(trajectories.locator(".line-chart-marker")).toHaveCount(4);
    await expect(trajectories.locator('[data-testid="interval"]')).toHaveCount(
      42,
    );
    await page.getByLabel("Annotations").click();
    await expect(trajectories.locator(".line-chart-marker")).toHaveCount(0);
    await expect(trajectories.locator('[data-testid="interval"]')).toHaveCount(
      0,
    );
    await expect(
      trajectories
        .locator("svg text")
        .getByText("Target range", { exact: true }),
    ).toHaveCount(0);

    await page.getByRole("tab", { name: "Target data" }).click();
    const target = page.getByTestId("target");
    await expect(target.locator(".line-chart-marker")).toHaveCount(0);
    await expect(target.locator('[data-testid="interval"]')).toHaveCount(0);
    await page.getByRole("tab", { name: "Projections" }).click();
    await expect(
      page.getByTestId("projections").locator(".line-chart-marker"),
    ).toHaveCount(0);

    await page.getByLabel("Annotations").click();
    await expect(
      page.getByTestId("projections").locator(".line-chart-marker"),
    ).not.toHaveCount(0);
  });

  test("target ranges are drawn as whiskers on the series they fit", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    // The fixture fits each of the 42 days' symptomatic incidence to a
    // range, so only that series' chart gets whiskers.
    const trajectories = page.getByTestId("trajectories");
    const charts = trajectories.locator(".line-chart-wrapper");
    await expect(charts).toHaveCount(2);
    const whiskers = (chart: Locator) =>
      chart.locator('[data-testid="interval"]');
    await expect(whiskers(charts.nth(0))).toHaveCount(42);
    await expect(whiskers(charts.nth(1))).toHaveCount(0);

    // The legend item hides them, on every chart that has them.
    const item = trajectories.getByRole("button", {
      name: "Target range",
      exact: true,
    });
    await expect(item).toHaveCount(2);
    await item.first().click();
    await expect(whiskers(trajectories)).toHaveCount(0);
    await expect(item.first()).toHaveAttribute("aria-pressed", "false");
    await item.last().click();
    await expect(whiskers(trajectories)).toHaveCount(42);

    await page
      .getByRole("group", { name: "View" })
      .getByRole("button", { name: "Credible intervals" })
      .click();
    await expect(whiskers(page.getByTestId("intervals"))).toHaveCount(42);

    await page.getByRole("tab", { name: "Target data" }).click();
    const target = page.getByTestId("target");
    await expect(whiskers(target)).toHaveCount(42);
    await expect(target.locator("th")).toContainText([
      /Symptomatic incidence lower/,
      /Symptomatic incidence upper/,
    ]);

    await page.getByRole("tab", { name: "Projections" }).click();
    await expect(whiskers(page.getByTestId("projections"))).toHaveCount(42 * 3);
  });

  test("a run under way says which generation it is on", async ({ page }) => {
    // The fixture cut off just after generation 2 starts: the third of five.
    const all = (await readFile(fixture, "utf8")).split("\n");
    const started = all.findIndex((line) => {
      const event = JSON.parse(line);
      return event.type === "generation_started" && event.generation === 2;
    });
    const lines = all.slice(0, started + 1);
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles({
      name: "partial.jsonl",
      mimeType: "application/jsonl",
      buffer: Buffer.from(lines.join("\n")),
    });
    await expect(page.getByTestId("status")).toHaveText(
      "Running Gen 2, 3 of 5",
    );
  });

  test("the posteriors table scrolls sideways on a narrow screen", async ({
    page,
  }) => {
    await page.setViewportSize({ width: 360, height: 800 });
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const wrapper = page.getByTestId("posteriors").locator(".scroll");
    const sizes = await wrapper.evaluate((el) => ({
      scroll: el.scrollWidth,
      client: el.clientWidth,
      right: el.getBoundingClientRect().right,
    }));
    expect(sizes.scroll).toBeGreaterThan(sizes.client);
    expect(sizes.right).toBeLessThanOrEqual(360);

    await wrapper.evaluate((el) => (el.scrollLeft = el.scrollWidth));
    await expect(
      wrapper.getByRole("columnheader", { name: "50% CI" }),
    ).toBeInViewport({ ratio: 1 });
  });

  test("the last run is reopened on the next visit until it is cleared", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    await page.reload();
    await expect(page.getByTestId("status")).toHaveText("Finished");
    await expect(page.locator(".source-name")).toHaveText(
      "renewal.jsonl (saved copy)",
    );
    await expect(page.locator(".gen-table tbody tr")).toHaveCount(5);

    await page.getByRole("button", { name: "Clear" }).click();
    await expect(page.getByTestId("status")).toHaveText("No run loaded");
    await expect(page.getByRole("button", { name: "Clear" })).toHaveCount(0);

    await page.reload();
    await expect(page.getByLabel("Load run.jsonl")).toBeVisible();
    await expect(page.getByTestId("status")).toHaveText("No run loaded");
  });

  test("legend items turn trajectories off and on, and the axes follow", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    // One chart per series, both following the same legend: a click on
    // either hides the item on both. An item is 20 lines and its legend key
    // on each chart.
    const section = page.getByTestId("trajectories");
    await expect(section).toContainText("20 rejected simulations");
    await expect(section.locator(".line-chart-wrapper")).toHaveCount(2);
    const lines = section.locator("svg path[stroke]");
    const all = await lines.count();
    const perItem = 2 * 21;
    const texts = () => section.locator("svg text").allTextContents();
    const before = await texts();
    const items = (label: string) =>
      section.getByRole("button", { name: label, exact: true });
    const item = (label: string) => items(label).first();
    // The legend's own text, which exported images carry.
    const labels = (label: string) =>
      section.locator("svg text").getByText(label, { exact: true });

    // Rejected starts off, struck through on every chart.
    for (const i of [0, 1]) {
      await expect(items("Rejected").nth(i)).toHaveAttribute(
        "aria-pressed",
        "false",
      );
      await expect(labels("Rejected").nth(i)).toHaveCSS(
        "text-decoration-line",
        "line-through",
      );
    }
    await item("Rejected").click();
    await expect(lines).toHaveCount(all + perItem);
    await items("Accepted").nth(1).click();
    await expect(lines).toHaveCount(all);

    // Hidden items stay in the legend, struck through, on every chart.
    for (const i of [0, 1]) {
      await expect(items("Accepted").nth(i)).toHaveAttribute(
        "aria-pressed",
        "false",
      );
      await expect(labels("Accepted").nth(i)).toHaveCSS(
        "text-decoration-line",
        "line-through",
      );
      await expect(items("Rejected").nth(i)).toHaveAttribute(
        "aria-pressed",
        "true",
      );
      await expect(labels("Rejected").nth(i)).toHaveCSS(
        "text-decoration-line",
        "none",
      );
    }

    // The axes fit what is left, the observed series.
    await item("Rejected").click();
    await expect(lines).toHaveCount(all - perItem);
    expect(await texts()).not.toEqual(before);

    // With everything off the legend is still there to turn it back on.
    await item("Observed").click();
    await expect(item("Observed")).toHaveAttribute("aria-pressed", "false");
    for (const label of ["Observed", "Accepted"]) await item(label).click();
    await expect(lines).toHaveCount(all);
    expect(await texts()).toEqual(before);
  });

  test("legend items work in an expanded trajectories chart", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const section = page.getByTestId("trajectories");
    await section.getByLabel("Chart options").first().click();
    await page.getByRole("menuitem", { name: "Fullscreen" }).click();

    // The expanded chart is a modal dialog over the page.
    const expanded = page.locator(".line-chart-wrapper.is-fullscreen");
    await expect(expanded).toBeVisible();
    const lines = expanded.locator("svg path[stroke]");
    const all = await lines.count();
    const rejected = expanded.getByRole("button", {
      name: "Rejected",
      exact: true,
    });

    // 20 lines and the item's legend key.
    await expect(rejected).toHaveAttribute("aria-pressed", "false");
    await rejected.click();
    await expect(lines).toHaveCount(all + 21);
    await expect(rejected).toHaveAttribute("aria-pressed", "true");

    await page.keyboard.press("Escape");
    await expect(expanded).toHaveCount(0);
    await expect(
      section.getByRole("button", { name: "Rejected", exact: true }).first(),
    ).toHaveAttribute("aria-pressed", "true");
  });

  test("the view switches between trajectories and credible intervals", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const section = page.getByTestId("trajectories");
    // Only the trajectories charts have a legend that toggles.
    const legendToggles = section.getByRole("group", {
      name: "Show or hide series",
    });
    const view = section.getByRole("group", { name: "View" });
    await view.getByRole("button", { name: "Credible intervals" }).click();
    // One chart per series.
    const intervals = page.getByTestId("intervals");
    await expect(intervals.locator(".line-chart-wrapper")).toHaveCount(2);
    // The title names the series, the subtitle what is in view.
    const intervalCharts = intervals.locator(".line-chart-wrapper");
    await expect(intervalCharts.first()).toContainText(
      "Credible intervals: Symptomatic incidence",
    );
    await expect(intervalCharts.first()).toContainText(
      "Gen 4, 20 of 100 accepted particles",
    );
    await expect(intervalCharts.last()).toContainText(
      "Credible intervals: Cumulative symptomatic incidence",
    );
    await expect(
      intervals.locator("svg text").getByText("Mean", { exact: true }),
    ).toHaveCount(2);
    await expect(legendToggles).toHaveCount(0);
    await expect(section.getByText("Facet by generation")).toHaveCount(0);

    // Every generation gets its own chart per series; they are never pooled.
    await section.getByRole("combobox", { name: "Generation" }).click();
    await page.getByRole("option", { name: "All generations" }).click();
    await expect(intervals.locator(".line-chart-wrapper")).toHaveCount(10);
    await expect(intervalCharts.first()).toContainText(
      "Credible intervals: Symptomatic incidence",
    );
    await expect(intervalCharts.first()).toContainText(
      "Prior, 20 of 100 accepted particles",
    );

    await view.getByRole("button", { name: "Trajectories" }).click();
    await expect(legendToggles).toHaveCount(2);
    await expect(intervals).toHaveCount(0);
  });

  test("the generation selector shows one generation or all of them", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const section = page.getByTestId("trajectories");
    // The first chart's title says what is in view.
    const subtitle = section.locator(".line-chart-wrapper").first();
    await expect(subtitle).toContainText("Trajectories: Symptomatic incidence");
    await expect(subtitle).toContainText(
      "Gen 4, 20 of 100 accepted particles, 20 rejected simulations",
    );

    await section.getByRole("combobox", { name: "Generation" }).click();
    await page.getByRole("option", { name: "All generations" }).click();
    await expect(subtitle).toContainText(
      "All generations, 100 of 500 accepted particles, 80 rejected simulations",
    );

    // Faceted, each generation gets its own chart per series, a series'
    // facets on shared axes.
    const charts = section.locator(".line-chart-wrapper");
    await expect(charts).toHaveCount(2);
    await section.getByText("Facet by generation").click();
    await expect(charts).toHaveCount(10);
    await expect(charts.first()).toContainText("Symptomatic incidence, Prior");
    await expect(charts.first()).toContainText("20 accepted, 0 rejected");
    await expect(charts.nth(5)).toContainText(
      "Cumulative symptomatic incidence, Prior",
    );
    const ticks = (i: number) =>
      charts
        .nth(i)
        .locator("svg text")
        .filter({ hasText: /^[\d,.]+$/ })
        .allTextContents();
    expect(await ticks(0)).toEqual(await ticks(4));

    await section.getByRole("combobox", { name: "Generation" }).click();
    await page.getByRole("option", { name: "Generation 2" }).click();
    await expect(subtitle).toContainText("Gen 2, 20 of 100");
    await expect(charts).toHaveCount(2);
    await expect(section.getByText("Facet by generation")).toHaveCount(0);
    await expect(page.locator(".gen-table tbody tr.selected")).toContainText(
      "2",
    );

    // Picking a generation elsewhere leaves "All generations".
    await section.getByRole("combobox", { name: "Generation" }).click();
    await page.getByRole("option", { name: "All generations" }).click();
    await page.locator(".gen-table tbody tr").nth(1).click();
    await expect(subtitle).toContainText("Gen 1, 20 of 100");
  });

  test("pairwise scatters report each pair's correlation", async ({ page }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    // Two parameters make one pair; choosing the other one swaps the axes.
    const section = page.getByTestId("correlations");
    // The table is the default view.
    await expect(section.locator("tbody tr")).toHaveCount(1);
    await expect(section.locator("tbody tr")).toContainText(
      "r0 ~ initial_infections",
    );
    await section.getByRole("button", { name: "Plots" }).click();
    await expect(section.locator(".line-chart-wrapper")).toHaveCount(1);
    await expect(section).toContainText(
      /r0 ~ initial_infections: r = -?\d\.\d\d \(Gen 4\)/,
    );
    await expect(section.getByRole("combobox", { name: "Sort" })).toHaveCount(
      0,
    );
    await section.getByRole("combobox", { name: "Parameter" }).click();
    await page.getByRole("option", { name: "initial_infections" }).click();
    await expect(section).toContainText("initial_infections ~ r0: r =");
  });

  test("pairwise scatters show every pair, sorted, or one parameter's", async ({
    page,
  }) => {
    // Three parameters: b follows a exactly, c runs against it loosely.
    await loadSyntheticRun(page, ["a", "b", "c"], 20, (i) => [
      i,
      2 * i,
      20 - i + (i % 3) * 4,
    ]);

    const section = page.getByTestId("correlations");
    const charts = section.locator(".line-chart-wrapper");
    await section.getByRole("button", { name: "Plots" }).click();
    // Every pair, strongest first.
    await expect(charts).toHaveCount(3);
    await expect(charts.first()).toContainText("a ~ b: r = 1.00");

    await section.getByRole("combobox", { name: "Sort" }).click();
    await page.getByRole("option", { name: "Weakest |r| first" }).click();
    await expect(charts.last()).toContainText("a ~ b: r = 1.00");

    await section.getByRole("combobox", { name: "Parameter" }).click();
    await page.getByRole("option", { name: "c", exact: true }).click();
    await expect(charts).toHaveCount(2);
    await expect(section).toContainText("c ~ a");
    await expect(section).toContainText("c ~ b");
    await expect(section).not.toContainText("a ~ b");
  });

  test("correlations rank every pair before paging, as plots or a table", async ({
    page,
  }) => {
    // Six parameters make 15 pairs; only the last two are tied exactly, so
    // a sort applied per page would not put them first.
    let state = 7;
    const random = () => {
      state = (state * 48271) % 2147483647;
      return state / 2147483647;
    };
    await loadSyntheticRun(
      page,
      ["p0", "p1", "p2", "p3", "p4", "p5"],
      40,
      () => {
        const p4 = random();
        return [random(), random(), random(), random(), p4, 3 * p4 + 1];
      },
    );

    const section = page.getByTestId("correlations");
    const charts = section.locator(".line-chart-wrapper");
    const status = section.getByTestId("page-status");
    const next = section.getByRole("button", { name: "Next page" });

    // The table, the default, holds all 15 on one page, strongest first.
    const rows = section.locator("tbody tr");
    await expect(rows).toHaveCount(15);
    await expect(status).toHaveCount(0);
    await expect(rows.first()).toContainText("p4 ~ p5");
    await expect(rows.first()).toContainText("1.00");

    // A row opens the plot page its pair is on.
    const eighth = (await rows.nth(7).locator("button").textContent())!.trim();
    await rows.nth(7).locator("button").click();
    await expect(status).toContainText("Page 2 of 3");
    await expect(section).toContainText(`${eighth}: r =`);

    // Plots page six at a time, in the same order.
    await section.getByRole("button", { name: "Previous page" }).click();
    await expect(status).toContainText("Page 1 of 3");
    await expect(status).toContainText("15 pairs");
    await expect(charts).toHaveCount(6);
    await expect(charts.first()).toContainText("p4 ~ p5: r = 1.00");
    await next.click();
    await expect(status).toContainText("Page 2 of 3");
    await expect(charts).toHaveCount(6);
    await next.click();
    await expect(charts).toHaveCount(3);
    await expect(next).toBeDisabled();

    await section.getByRole("button", { name: "Table" }).click();
    await section.getByRole("combobox", { name: "Sort" }).click();
    await page.getByRole("option", { name: "By name" }).click();
    await expect(rows.first()).toContainText("p0 ~ p1");
  });

  test("dragging across a chart zooms it, and the reset button undoes it", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const chart = page
      .getByTestId("trajectories")
      .locator(".line-chart-wrapper")
      .first();
    await chart.scrollIntoViewIfNeeded();
    const ticks = () =>
      chart
        .locator("svg text")
        .filter({ hasText: /^[\d,.]+$/ })
        .allTextContents();
    const before = await ticks();
    const reset = chart.getByRole("button", { name: /reset/i });
    await expect(reset).toHaveCount(0);

    const box = (await chart.boundingBox())!;
    const y = box.y + box.height * 0.6;
    await page.mouse.move(box.x + box.width * 0.4, y);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * 0.6, y, { steps: 5 });
    await page.mouse.up();
    await expect(reset).toBeVisible();
    expect(await ticks()).not.toEqual(before);

    await reset.click();
    await expect(reset).toHaveCount(0);
    expect(await ticks()).toEqual(before);
  });

  test("chart tooltips name their series", async ({ page }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const hover = async (testId: string, fraction: number) => {
      const chart = page
        .getByTestId(testId)
        .locator(".line-chart-wrapper, .bar-chart-wrapper")
        .first();
      await chart.scrollIntoViewIfNeeded();
      const box = (await chart.boundingBox())!;
      await page.mouse.move(
        box.x + box.width * fraction,
        box.y + box.height * 0.5,
      );
      return chart.locator(".chart-tip");
    };

    // Trajectories summarize the lines under the cursor; the credible
    // intervals give each band's bounds. Both inside the fitted window.
    const trajectories = await hover("trajectories", 0.1);
    await expect(trajectories).toContainText("Observed");
    await expect(trajectories).toContainText("Mean");
    await expect(trajectories).toContainText("Accepted median");
    await expect(trajectories).toContainText("Accepted range");
    await expect(trajectories).not.toContainText("Rejected range");
    const view = page
      .getByTestId("trajectories")
      .getByRole("group", { name: "View" });
    await view.getByRole("button", { name: "Credible intervals" }).click();
    const intervals = await hover("trajectories", 0.1);
    await expect(intervals).toContainText("Mean");
    await expect(intervals).toContainText("Median");
    await expect(intervals).toContainText("50% band");
    await expect(intervals).toContainText("90% band");
    await view.getByRole("button", { name: "Trajectories" }).click();

    const overlay = await hover("overlays", 0.45);
    await expect(overlay).toContainText("Density at r0 =");
    await expect(overlay).toContainText("Prior");
    await expect(overlay).toContainText("Gen 4");

    const cell = await hover("cells", 0.45);
    await expect(cell).toContainText("Mass at r0 ≈");

    // Inside the fitted window both series show; past it only the median.
    await page.getByRole("tab", { name: "Projections" }).click();
    const fitted = await hover("projections", 0.1);
    await expect(fitted).toContainText("Median");
    await expect(fitted).toContainText("Observed");
    const projected = await hover("projections", 0.6);
    await expect(projected).toContainText("Median");
    await expect(projected).not.toContainText("Observed");
  });

  test("sections collapse, stay in the export, and are remembered", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    // Every Calibration section has a toggle in its heading.
    for (const title of [
      "Posteriors",
      "Trajectories",
      "Posterior across generations",
      "Per generation",
      "Parameter correlations",
    ])
      await expect(
        page.getByRole("heading", { name: title }).getByRole("button"),
      ).toHaveAttribute("aria-expanded", "true");

    const section = page.getByTestId("trajectories");
    const toggle = section.getByRole("heading").getByRole("button");
    const chart = section.locator(".line-chart-wrapper").first();
    await expect(chart).toBeVisible();
    const width = (await chart.boundingBox())!.width;

    // A collapsed section keeps its heading; its charts are hidden but
    // keep their width, so exports still draw them.
    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-expanded", "false");
    await expect(chart).toBeHidden();
    await expect(section.getByRole("heading")).toHaveText("Trajectories");
    expect((await chart.boundingBox())!.width).toBe(width);
    await expect(page.getByTestId("posteriors").locator("table")).toBeVisible();

    await page.reload();
    await expect(page.getByTestId("status")).toHaveText("Finished");
    await expect(toggle).toHaveAttribute("aria-expanded", "false");
    await expect(chart).toBeHidden();

    await toggle.click();
    await expect(chart).toBeVisible();
  });

  test("the trajectories tooltip stops at every index, whatever is showing", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const section = page.getByTestId("trajectories");
    const chart = section.locator(".line-chart-wrapper").first();
    const tip = chart.locator(".chart-tip");
    const hover = async () => {
      await chart.scrollIntoViewIfNeeded();
      const box = (await chart.boundingBox())!;
      await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.5);
      await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
    };

    // Past the 42 fitted days there is no observed point, only trajectories.
    await hover();
    await expect(tip).toContainText(/Index [78]\d/);
    await expect(tip).toContainText("Accepted median");
    await expect(tip).not.toContainText("Observed");

    await section
      .getByRole("button", { name: "Observed", exact: true })
      .first()
      .click();
    await hover();
    await expect(tip).toContainText(/Index [78]\d/);
    await expect(tip).toContainText("Accepted median");
  });

  test("calendar time draws the series charts on dates from a start date", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const axis = page.getByTestId("time-axis");
    const chart = page
      .getByTestId("trajectories")
      .locator(".line-chart-wrapper")
      .first();
    await expect(chart).toContainText("Index");

    // Calendar time without a start date stays on the index.
    await axis.getByRole("button", { name: "Calendar time" }).click();
    await expect(chart).toContainText("Index");

    const start = axis.getByLabel("Start date");
    await start.fill("2026-01-05");
    await start.press("Enter");
    await expect(chart).toContainText("Date");
    await expect(chart).toContainText("Jan");
    await expect(chart).toContainText("Feb");
    // Markers and target ranges move with the series.
    await expect(
      page.getByTestId("trajectories").locator(".line-chart-marker"),
    ).toHaveCount(4);

    await chart.scrollIntoViewIfNeeded();
    const box = (await chart.boundingBox())!;
    await page.mouse.move(box.x + box.width * 0.1, box.y + box.height * 0.5);
    await expect(chart.locator(".chart-tip")).toContainText(
      /2026-01-\d\d \(index \d+\)/,
    );

    // Weekly steps stretch the 168 projected indices over three years.
    await axis.getByRole("combobox", { name: "Step" }).click();
    await page.getByRole("option", { name: "Weekly" }).click();
    await expect(chart).toContainText("2028");
    const downloading = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export outputs" }).click();
    const entries = unzipSync(
      new Uint8Array(await readFile((await (await downloading).path())!)),
    );
    const trajectories = strFromU8(entries["trajectories.csv"]!).split("\n");
    expect(trajectories[0]).toBe("generation,particle,series,index,date,value");
    expect(trajectories[1]).toMatch(/,0,2026-01-05,/);
    expect(trajectories[2]).toMatch(/,1,2026-01-12,/);

    // Remembered for this run.
    await page.reload();
    await expect(page.getByTestId("status")).toHaveText("Finished");
    await expect(
      page.getByTestId("time-axis").getByLabel("Start date"),
    ).toHaveValue("2026-01-05");
    await expect(
      page.getByTestId("trajectories").locator(".line-chart-wrapper").first(),
    ).toContainText("Date");

    await page
      .getByTestId("time-axis")
      .getByRole("button", { name: "Model time" })
      .click();
    await expect(
      page.getByTestId("trajectories").locator(".line-chart-wrapper").first(),
    ).toContainText("Index");
  });

  test("a run whose log gives a calendar opens in calendar time", async ({
    page,
  }) => {
    const text = await readFile(fixture, "utf8");
    const calendar = JSON.stringify({
      type: "calendar",
      calendar: { start: "2025-11-03", step_days: 3 },
    });
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles({
      name: "renewal.jsonl",
      mimeType: "application/jsonl",
      buffer: Buffer.from(`${text.trimEnd()}\n${calendar}\n`),
    });
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const axis = page.getByTestId("time-axis");
    await expect(axis.getByLabel("Start date")).toHaveValue("2025-11-03");
    await expect(axis.getByRole("combobox", { name: "Step" })).toContainText(
      "Every 3 days",
    );
    const chart = page
      .getByTestId("trajectories")
      .locator(".line-chart-wrapper")
      .first();
    await expect(chart).toContainText("Date");
    await expect(chart).toContainText("2026");

    // Model time is still a click away, and remembered over the log's.
    await axis.getByRole("button", { name: "Model time" }).click();
    await expect(chart).toContainText("Index");
    await page.reload();
    await expect(page.getByTestId("status")).toHaveText("Finished");
    await expect(
      page.getByTestId("trajectories").locator(".line-chart-wrapper").first(),
    ).toContainText("Index");
  });

  test("exports particles, trajectories, and every plot as one zip", async ({
    page,
  }) => {
    await page.goto("/");
    await page.getByLabel("Load run.jsonl").setInputFiles(fixture);
    await expect(page.getByTestId("status")).toHaveText("Finished");

    const charts = await page.locator("[data-export-name]").count();
    const downloading = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export outputs" }).click();
    const download = await downloading;
    expect(download.suggestedFilename()).toBe("renewal-outputs.zip");

    const entries = unzipSync(
      new Uint8Array(await readFile(await download.path())),
    );
    const names = Object.keys(entries);

    // 5 generations of 100 particles and 20 trajectories each in the fixture.
    const particles = strFromU8(entries["particles.csv"]!).split("\n");
    expect(particles[0]).toBe(
      "generation,particle,weight,distance,seed,r0,initial_infections",
    );
    expect(particles).toHaveLength(1 + 5 * 100);
    const trajectories = strFromU8(entries["trajectories.csv"]!).split("\n");
    expect(trajectories[0]).toBe("generation,particle,series,index,value");
    expect(new Set(trajectories.slice(1).map((r) => r.split(",")[0]))).toEqual(
      new Set(["0", "1", "2", "3", "4"]),
    );
    expect(new Set(trajectories.slice(1).map((r) => r.split(",")[2]))).toEqual(
      new Set(["Symptomatic incidence", "Cumulative symptomatic incidence"]),
    );

    const posteriors = strFromU8(entries["posteriors.csv"]!).split("\n");
    expect(posteriors[0]).toBe(
      "generation,parameter,mean,sd,q05,q25,median,q75,q95",
    );
    expect(posteriors).toHaveLength(1 + 5 * 2);

    const plots = names.filter((n) => n.startsWith("plots/"));
    expect(charts).toBeGreaterThan(0);
    expect(plots).toHaveLength(charts);
    for (const name of plots) {
      expect(name).toMatch(/\.png$/);
      expect([...entries[name]!.slice(0, 4)]).toEqual([0x89, 0x50, 0x4e, 0x47]);
      expect(entries[name]!.length).toBeGreaterThan(1000);
    }
  });
});

test("an opened file is followed, and reopened on the next visit", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.getByLabel("Load run.jsonl")).toHaveCount(0);

  // A real handle, from the origin private file system, stands in for the
  // picker's.
  await page.evaluate(
    async (text) => {
      const root = await navigator.storage.getDirectory();
      const handle = await root.getFileHandle("run.jsonl", { create: true });
      const writable = await handle.createWritable();
      await writable.write(text);
      await writable.close();
      (
        window as unknown as { showOpenFilePicker: () => Promise<unknown[]> }
      ).showOpenFilePicker = async () => [handle];
    },
    await readFile(fixture, "utf8"),
  );

  await page.getByRole("button", { name: "Open run.jsonl" }).click();
  await expect(page.getByTestId("status")).toHaveText("Finished");
  await expect(page.locator(".source-name")).toHaveText("run.jsonl (watching)");

  await page.reload();
  await expect(page.getByTestId("status")).toHaveText("Finished");
  await expect(page.locator(".source-name")).toHaveText("run.jsonl (watching)");

  await page.getByRole("button", { name: "Clear" }).click();
  await expect(page.getByTestId("status")).toHaveText("No run loaded");
  await page.reload();
  await expect(
    page.getByRole("button", { name: "Open run.jsonl" }),
  ).toBeVisible();
  await expect(page.getByTestId("status")).toHaveText("No run loaded");
});

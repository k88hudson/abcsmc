import { defineConfig } from "vitepress";

export default defineConfig({
  title: "abcsmc",
  description:
    "Approximate Bayesian Computation via Sequential Monte Carlo in Rust",
  base: process.env.BASE_URL || "/",
  cleanUrls: true,
  markdown: {
    math: true,
  },
  themeConfig: {
    nav: [
      { text: "User Guide", link: "/guide/getting-started" },
      { text: "Methodology", link: "/methodology/abc-smc" },
    ],
    sidebar: [
      {
        text: "User Guide",
        items: [
          { text: "Getting Started", link: "/guide/getting-started" },
          { text: "Models and Priors", link: "/guide/models-and-priors" },
          {
            text: "Distances and Schedules",
            link: "/guide/distances-and-schedules",
          },
          {
            text: "Observing, Viewer, and Resuming",
            link: "/guide/observing-and-resuming",
          },
          {
            text: "Posteriors, Projections, and Kernels",
            link: "/guide/posteriors-and-projections",
          },
        ],
      },
      {
        text: "Algorithm & Methodology",
        items: [
          { text: "ABC-SMC Overview", link: "/methodology/abc-smc" },
          {
            text: "Kernels and Adaptation",
            link: "/methodology/kernels-and-adaptation",
          },
          {
            text: "Schedules, Diagnostics, and Seeding",
            link: "/methodology/schedules-and-diagnostics",
          },
        ],
      },
    ],
    search: {
      provider: "local",
    },
    outline: {
      level: [2, 3],
    },
  },
});

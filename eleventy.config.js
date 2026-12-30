const syntaxHighlight = require("@11ty/eleventy-plugin-syntaxhighlight");

module.exports = function (eleventyConfig) {
  eleventyConfig.addPlugin(syntaxHighlight);

  // The landing page and its template assets are plain static files.
  eleventyConfig.addPassthroughCopy("index.html");
  eleventyConfig.addPassthroughCopy("assets");
  eleventyConfig.addPassthroughCopy({ "node_modules/prismjs/themes/prism-okaidia.css": "assets/css/prism.css" });

  eleventyConfig.addCollection("posts", (api) =>
    api.getFilteredByGlob("posts/*.md").sort((a, b) => b.date - a.date)
  );
  eleventyConfig.addFilter("prettyDate", (d) =>
    new Date(d).toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" })
  );
  eleventyConfig.addFilter("isoDate", (d) => new Date(d).toISOString().slice(0, 10));
  eleventyConfig.addFilter("readingTime", (content) => {
    const words = String(content).replace(/<pre[\s\S]*?<\/pre>/g, " ").replace(/<[^>]+>/g, " ").split(/\s+/).length;
    return Math.max(1, Math.round(words / 200));
  });
  eleventyConfig.addFilter("tagSet", (posts) => {
    const c = {};
    posts.forEach((p) => (p.data.tags || []).forEach((t) => (c[t] = (c[t] || 0) + 1)));
    return Object.entries(c).sort((a, b) => b[1] - a[1]);
  });
  eleventyConfig.addFilter("tagLabel", (t) => t.replace(/-/g, " "));
  eleventyConfig.addFilter("json", (v) => JSON.stringify(v));

  eleventyConfig.ignores.add("README.md");
  eleventyConfig.ignores.add("tools/**");

  return {
    templateFormats: ["md", "njk"],
    markdownTemplateEngine: "njk",
    dir: { input: ".", output: "_site", includes: "_includes" },
  };
};

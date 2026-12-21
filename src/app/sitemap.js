// src/app/sitemap.js

import { blogPosts } from "@/data/blogs";
import { projects } from "@/data/projects";
import { getSitemapHosts } from "@/data/redirects";
import { talkHasExtras, talks } from "@/data/talks";
import { fetchCloudflareRedirectEntries } from "@/lib/cloudflare";

const SITE_URL = "https://stimmie.dev";

// Static (non-dynamic) routes the site exposes. Keep this list in sync with the
// app router; routes under /r/* are redirect handlers and intentionally excluded
// — the redirect targets surface via the Cloudflare Bulk Redirect sync below.
const staticRoutes = [
  { path: "/", changeFrequency: "weekly", priority: 1.0 },
  { path: "/talks", changeFrequency: "monthly", priority: 0.8 },
  { path: "/projects", changeFrequency: "monthly", priority: 0.8 },
  { path: "/blog", changeFrequency: "monthly", priority: 0.7 },
  { path: "/opportunities", changeFrequency: "weekly", priority: 0.75 },
  { path: "/career", changeFrequency: "monthly", priority: 0.7 },
  { path: "/hire", changeFrequency: "monthly", priority: 0.6 },
  { path: "/resume-workshop", changeFrequency: "monthly", priority: 0.7 },
  { path: "/keys", changeFrequency: "yearly", priority: 0.4 },
  { path: "/get14", changeFrequency: "yearly", priority: 0.5 },
  { path: "/get14/cheatsheet", changeFrequency: "yearly", priority: 0.5 },
  { path: "/get14/drills", changeFrequency: "yearly", priority: 0.4 },
  { path: "/about", changeFrequency: "yearly", priority: 0.5 },
  { path: "/contact", changeFrequency: "yearly", priority: 0.4 },
  { path: "/archive", changeFrequency: "yearly", priority: 0.3 },
  { path: "/privacy", changeFrequency: "yearly", priority: 0.2 },
  { path: "/terms", changeFrequency: "yearly", priority: 0.2 },
  { path: "/changelog", changeFrequency: "monthly", priority: 0.4 },
];

// Regenerate the sitemap once an hour. Combined with the fetch-level
// revalidate inside the Cloudflare helper, this means a Bulk Redirect added
// in the CF dashboard appears in /sitemap.xml within ~1h with no redeploy.
export const revalidate = 3600;

export default async function sitemap() {
  const now = new Date();

  const staticEntries = staticRoutes.map((r) => ({
    url: `${SITE_URL}${r.path}`,
    lastModified: now,
    changeFrequency: r.changeFrequency,
    priority: r.priority,
  }));

  const blogEntries = blogPosts.map((b) => {
    const posted = new Date(b.date);
    return {
      url: `${SITE_URL}/blog/${b.slug}`,
      lastModified: Number.isNaN(posted.getTime()) ? now : posted,
      changeFrequency: "yearly",
      priority: 0.6,
    };
  });

  const talkEntries = talks.filter(talkHasExtras).map((t) => ({
    url: `${SITE_URL}/talks/${t.slug}`,
    lastModified: now,
    changeFrequency: "yearly",
    priority: 0.6,
  }));

  const projectEntries = projects.map((p) => ({
    url: `${SITE_URL}/projects/${p.slug}`,
    lastModified: now,
    changeFrequency: "yearly",
    priority: 0.6,
  }));

  // Pull every concrete URL configured as a Cloudflare Bulk Redirect
  // (apex /r/<slug> + each <category>.stimmie.dev/<slug> the migration
  // script provisioned). The host whitelist is derived from the same
  // source of truth that drives the migration, so the sitemap and the
  // CF state agree by construction.
  //
  // Fails safely to [] when env vars are missing or the API is unreachable.
  const cfEntries = await fetchCloudflareRedirectEntries({
    hosts: getSitemapHosts(),
  });

  // Dedupe by URL. Hand-curated entries win over CF-derived ones if the same
  // path appears in both — this preserves the priority/changeFrequency we
  // actually want for first-class routes.
  const merged = [
    ...staticEntries,
    ...blogEntries,
    ...talkEntries,
    ...projectEntries,
    ...cfEntries,
  ];
  const seen = new Set();
  return merged.filter((e) => {
    if (seen.has(e.url)) return false;
    seen.add(e.url);
    return true;
  });
}

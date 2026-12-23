// src/data/projects.js

// Shared projects data used by the home bento, the /projects listing, and per-project pages.
// Slugs are intentionally explicit (not derived from title) so URLs remain stable
// even if a title is edited. Add new projects at the bottom; never reuse a slug.

export const projects = [
  {
    slug: "hearthcraft",
    title: "HearthCraft",
    src: "/projects/project1.jpg",
    date: "2018 – 2025",
    description:
      "A long-running, non-pay-to-win Minecraft survival server and community I built and led for seven years: 40,000+ players, zero resets, and a lot of lessons in infra, moderation, and keeping a place actually safe.",
    body: [
      "At 13 I turned a hobby into HearthCraft: a survival Minecraft server I ran from 2018 through 2025. What started as learning to host on managed and bare-metal boxes (plugins, Docker, backups, all of it) grew into a community of 40,000+ players over seven years.",
      "The server never reset. That was the point: a persistent world where people could build, hang out, and come back to the same place. I kept it non-pay-to-win, wrote and configured Java plugins, handled moderation, and treated it less like a game and more like a small platform with real ops work.",
      "Revenue from optional cosmetics helped fund college and occasional charitable givebacks. Running HearthCraft taught me more about reliability, community dynamics, and saying no to bad ideas than most of my early coding jobs combined.",
    ],
    tags: ["Minecraft", "Docker", "Java", "Community"],
    link: "https://hearthcraft.stimmie.dev",
  },
  {
    slug: "atlas-of-my-skies",
    title: "Atlas Of My Skies",
    src: "/projects/project2.jpg",
    date: "2025",
    description:
      "A photography portfolio mapping the skies I've chased: sunsets, storms, and the quiet in-between, told as a visual story rather than a grid of pretty pictures.",
    body: [
      "Atlas of My Skies is a photography project I launched in 2025. I've been taking photos of the sky for years, on commutes, photowalks, and random Tuesdays when the light looked right, and this site is my attempt to give that habit a narrative.",
      "Instead of dumping images into an album, Atlas organizes them as a story: places, moods, and sequences that connect how I see the world above the horizon. It's part portfolio, part journal, and a reminder that not every project has to ship code.",
    ],
    tags: ["Photography", "Storytelling"],
  },
  {
    slug: "room-tba",
    title: "Room TBA",
    src: "/projects/room-tba.png",
    date: "2025",
    description:
      "An immersive 3D campus viewer and search tool for UPLB. Find rooms, dorms, buildings, colleges, and divisions without getting lost on day one.",
    body: [
      "Room TBA is a campus navigation project I built in 2025 for the University of the Philippines Los Baños. Freshies and returning students alike struggle to figure out where their classes actually are: room numbers buried in PDFs, buildings with names that don't match the map in your head.",
      "The site combines a searchable directory of rooms, dorms, buildings, colleges, and divisions with a 3D campus viewer built on Astro. You can look up where you need to be and orient yourself in space before you end up late to class because you took the wrong footpath.",
    ],
    tags: ["3D", "Astro", "Campus"],
    link: "https://room-tba.uplb.tools",
  },
  {
    slug: "elbi-gradesim",
    title: "Elbi GradeSim",
    src: "/projects/elbi-gradesim.png",
    date: "2025",
    description:
      "A grade simulator and course-planning tool for UPLB students. Model your GWA, chase Latin honors, and stress-test schedules before enrollment locks you in.",
    body: [
      "Elbi GradeSim started from a familiar student problem: you won't know your final GWA until grades are in, but you still need to plan next semester and figure out whether that 1-unit elective is worth the risk.",
      "Built in 2025 with Next.js, it lets UPLB students simulate grades, track progress toward Latin honors, and experiment with course loads. It's the kind of nerdy tooling I wish I'd had in my own freshman year.",
    ],
    tags: ["Tooling", "Education", "Next.js"],
    link: "https://gradesim.stimmie.dev",
  },
  {
    slug: "uplb-dsg-website",
    title: "UPLB Data Science Guild Website",
    src: "/projects/uplb-dsg-website.png",
    date: "2025",
    description:
      "The official website for the UPLB Data Science Guild, designed and built as project lead for the org where I help run workshops and community events.",
    body: [
      "I led the design and development of the UPLB Data Science Guild's official website in 2025. DSG runs workshops, study groups, and events for students interested in data science and software. The site needed to reflect that energy without feeling like generic org-page template sludge.",
      "I handled the visual design, information architecture, and implementation so members had a proper home for announcements, resources, and recruitment. It's one of those projects where leadership and craft overlap: you're building for a community you're already part of.",
    ],
    tags: ["Web", "Leadership", "Design"],
    link: null,
  },
  {
    slug: "kape",
    title: "Kape",
    src: "/projects/project4.jpg",
    date: "2026",
    description:
      "A free, open-source “buy me a coffee” alternative tailored for local creators: tip jars without the platform tax.",
    body: [
      "Kape is my take on creator support: a lightweight tipping page at kape.stimmie.dev that skips the usual platform cut and keeps things simple for people who want to say thanks with a coffee (or three).",
      "It's open source and built for the Philippine creator context: familiar payment rails, no dark patterns, and a URL you actually own. If my projects or guides helped you out, that's where the kape goes.",
    ],
    tags: ["Monetization", "Open Source", "Creator Economy"],
    link: "https://kape.stimmie.dev",
  },
  {
    slug: "pics",
    title: "Pics",
    src: "/projects/pics.jpg",
    date: "2026",
    description:
      "A full-screen wall of my camera roll: hundreds of unedited photos in random order, with a subtle vintage tint and zero explanation.",
    body: [
      "pics.stimmie.dev is the least curated thing I have ever shipped on purpose. It takes years of photos straight from my camera roll (street corners, breakfasts, ruins, friends) and throws them onto one full-screen grid, shuffled on every visit.",
      "There is no framework and no build step: a Python script converts the originals (including HEIF) into optimized WebP renditions and a tiny manifest, and a single static HTML page renders the wall with a keyboard-and-swipe lightbox. A CSS filter gives every frame the same faded vintage tint so the chaos still feels like one archive.",
    ],
    tags: ["Photography", "Static Site", "Vanilla JS"],
    link: "https://pics.stimmie.dev",
  },
  {
    slug: "ph-tools",
    title: "PH Tools",
    src: "/projects/ph-tools.png",
    date: "2026",
    description:
      "Free calculators for Filipinos. You get your take-home pay, 13th month or 8% flat tax with the rule behind the number.",
    body: [
      "PH Tools started selfishly. I wanted to know my own take-home pay after SSS, PhilHealth, Pag-IBIG and withholding tax, and every calculator I found was outdated, buried under pop-ups, or secretive about where its numbers came from. I read the circulars and built one for myself.",
      "Then friends asked for a 13th month calculator. A freelancer asked about the 8% flat tax. Someone needed BIR zonal values for a property sale. It's 63 tools now, and I still maintain it solo.",
      "Every tool has a write-up under it that explains the rule it follows. The formulas and their tests are open on GitHub. If a number looks wrong, read the code. Nothing you type leaves your browser.",
    ],
    tags: ["Next.js", "Calculators", "Open Source"],
    link: "https://www.phtools.me",
  },
  {
    slug: "eduvisuals-ph",
    title: "EduVisuals PH",
    src: "/projects/eduvisuals-ph.png",
    date: "2026",
    description:
      "Free interactive science and math tools for Philippine classrooms, built to pair with the DepEd MATATAG curriculum.",
    body: [
      "I run Python and machine learning workshops for students around the country, and I kept hitting the same wall. A kid can recite that the area of a circle is πr² and still go quiet when I ask what happens if you double the radius.",
      "EduVisuals PH is my attempt to fix that. Each tool lets you poke at one idea until it makes sense. You slice buko pies to add fractions, or use tumbang preso to see projectile motion. A written deep-dive sits under every tool for when you want the math.",
      "It's mostly Grades 7 to 10 science and math, and it's open source.",
    ],
    tags: ["Education", "React", "Three.js"],
    link: "https://eduvisualsph.tech",
  },
  {
    slug: "alamilyon",
    title: "Alamilyon",
    src: "/projects/alamilyon.png",
    date: "2026",
    description:
      "A free daily trivia game for Filipinos. Everyone gets the same 7 questions, and the rarest answer scores the most.",
    body: [
      "Alamilyon gives everyone the same 7 questions a day. A new set comes out at midnight Philippine time. You get 25 seconds per question, and the fewer people who gave your answer, the more it's worth.",
      "A rare answer scores 100 points and the most common one scores 5. Every point takes you 10 meters deeper, which is where the tagline sisid sa kahirapan comes from.",
      "It's inspired by krillion.io, and I made it for Filipinos. There's an endless mode with 3 lives and a party mode for friends. You don't need an account.",
    ],
    tags: ["Game", "Trivia", "Pixel Art"],
    link: "https://alamilyon.com",
  },
];

export function getProjectBySlug(slug) {
  return projects.find((p) => p.slug === slug);
}

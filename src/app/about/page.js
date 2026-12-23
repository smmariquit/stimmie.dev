// src/app/about/page.js

import Link from "next/link";
import PageShell from "@/components/neo/PageShell";

export const metadata = {
  title: "About",
  description:
    "Simonee Mariquit, known online as Stimmie, is a software engineer and UP Los Baños student who builds web tools, runs communities and gives talks.",
};

export default function AboutPage() {
  return (
    <PageShell title="~ about ~" current="/about" maxWidth="52rem">
      <div className="space-y-4 text-lg leading-relaxed">
        <p>
          I&apos;m Simonee Mariquit, and most people call me Stimmie. I write
          software for a living and I study at the University of the Philippines
          Los Baños. I work remotely from Metro Manila as a software engineer at
          Navegante, and I&apos;ve freelanced since 2022.
        </p>
        <p>
          I started with Minecraft. In 2018 I began running HearthCraft, a
          survival server that never reset and grew to more than 40,000 players
          over seven years. Hosting it taught me most of what I know about
          infrastructure, moderation and keeping a community safe.
        </p>
        <p>
          These days I build tools for students, such as{" "}
          <Link href="/projects/room-tba">Room TBA</Link> and{" "}
          <Link href="/projects/elbi-gradesim">Elbi GradeSim</Link>. I tutor math,
          computer science and programming. I&apos;ve also given{" "}
          <Link href="/talks">talks and workshops</Link>{" "}
          on data science and tech
          careers, I founded UX Elbi, co-founded Pizza &amp; Friends and
          volunteer with Data Engineering Pilipinas.
        </p>
        <p>
          This site holds my <Link href="/career">career history</Link>,{" "}
          <Link href="/projects">projects</Link> and <Link href="/blog">blog</Link>.
          The <Link href="/opportunities">opportunities</Link>{" "}
          page is a personal
          roundup of hackathons, internships and programs for students in the
          Philippines. It isn&apos;t an official listing, and each entry links to the
          organizer&apos;s own page.
        </p>
        <p>
          To reach me, see the <Link href="/contact">contact page</Link>.
        </p>
      </div>
    </PageShell>
  );
}

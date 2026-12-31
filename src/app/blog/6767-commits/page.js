import Link from "next/link";
import PageShell from "@/components/neo/PageShell";

const title = "Your GitHub graph can spell 676767";
const desc =
  "I already had 16,910 contributions this year. I need 50,766 fake ones to fix that.";

export const metadata = {
  title,
  description: desc,
  openGraph: {
    title,
    description: desc,
    url: "https://stimmie.dev/blog/6767-commits",
    type: "article",
    images: [{ url: "/blog/6767-commits/cover.png", width: 1200, height: 630 }],
  },
  twitter: {
    card: "summary_large_image",
    title,
    description: desc,
    images: ["/blog/6767-commits/cover.png"],
  },
};

function Figure({ src, alt, caption }) {
  return (
    <figure className="my-6">
      <img
        src={src}
        alt={alt}
        className="w-full border-2 border-current"
        loading="lazy"
      />
      <figcaption className="mt-2 text-sm neo-muted font-mono">
        {caption}
      </figcaption>
    </figure>
  );
}

export default function SixSevenCommitsPage() {
  return (
    <PageShell title={title} current="/blog" maxWidth="52rem">
      <p className="mb-4 text-base">
        <Link href="/blog">◄ back to blog</Link>
      </p>

      <article className="neo-prose">
        <p className="text-base neo-muted font-mono">December 2026</p>

        <p>
          Your GitHub profile has a graph with one square for every day of the
          past year. It&apos;s 7 squares tall and about 53 wide. That&apos;s
          enough room to write 676767.
        </p>

        <Figure
          src="/blog/6767-commits/cover.png"
          alt="A GitHub contribution graph where the green squares spell 676767, under the text 6,767 commits"
          caption="What an empty account would look like."
        />

        <p>
          I made a page for this at{" "}
          <a href="https://6767.stimmie.dev">6767.stimmie.dev</a>. You type your
          username and it reads your public graph. Then it tells you how many
          fake commits you need to land on exactly 6,767 contributions.
        </p>

        <p>I typed mine in and I already had 16,910 :(</p>

        <p>
          I can&apos;t un-commit my whole year. The next number that&apos;s
          still funny is 67,676. I&apos;d need 50,766 fake commits to get there
          LMAO
        </p>

        <Figure
          src="/blog/6767-commits/my-graph.png"
          alt="The 6767 commits page showing smmariquit's graph with 676767 in bright green over a year of darker squares"
          caption="The dark green squares are my actual work."
        />

        <p>
          It works because git believes any date you give it. You can commit
          something today and say it&apos;s from March, and GitHub colors in
          March for you.
        </p>

        <p>
          The colors took more care. GitHub shades each day by comparing it to
          your busiest days. If one square has way too many commits, the others
          go dark and nobody can read the 6. The script keeps adding to
          whichever square in the digits has the fewest commits. They all end up
          the same green.
        </p>

        <p>
          Making 50,000 commits takes about 2.5 seconds, by the way. Git can
          read them all in one go. They have messages like &quot;67 (12 of
          50766)&quot;.
        </p>

        <p>
          GitHub&apos;s rules ban fake activity, but I couldn&apos;t find anyone
          who got banned for this. I still haven&apos;t pushed mine! The commits
          go in their own repo, so you can delete it to undo everything.
        </p>

        <p>
          You can also just save the picture and commit nothing. If a recruiter
          asks about your green squares, send them that.
        </p>
      </article>
    </PageShell>
  );
}

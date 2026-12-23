import Link from "next/link";
import PageShell from "@/components/neo/PageShell";

const desc =
  "A lot of people only ever see your app in someone else's screenshot. I took one of GradeSim, and it wasn't good.";

export const metadata = {
  title: "Every screen in your app will be screenshotted",
  description: desc,
  openGraph: {
    title: "Every screen in your app will be screenshotted",
    description: desc,
    url: "https://stimmie.dev/blog/every-screen-will-be-screenshotted",
    type: "article",
    images: [{ url: "/blog/every-screen-will-be-screenshotted/cover.png" }],
  },
  twitter: {
    card: "summary_large_image",
    images: ["/blog/every-screen-will-be-screenshotted/cover.png"],
  },
};

function Figure({ src, alt, caption, narrow }) {
  return (
    <figure className={narrow ? "my-6 mx-auto max-w-sm" : "my-6"}>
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

export default function EveryScreenPage() {
  return (
    <PageShell
      title="Every screen in your app will be screenshotted"
      current="/blog"
      maxWidth="52rem"
    >
      <p className="mb-4 text-base">
        <Link href="/blog">◄ back to blog</Link>
      </p>

      <article className="neo-prose">
        <p className="text-base neo-muted font-mono">December 2026</p>

        <p>
          When grades come out, UPLB students post their GWA. I work on{" "}
          <a href="https://gradesim.uplb.tools">GradeSim</a>, a grade calculator
          for UPLB, and in November I took that screenshot myself. The ones here
          use a sample student, not my grades.
        </p>

        <p>
          The GWA and the units passed were at the top, which is what you&apos;d
          want to show. Then came a switch between By sem and By year, an
          &quot;Add or edit grades&quot; button, and a box for course
          substitutions and for backing up or clearing your data. Your actual
          sems only started after all that.
        </p>

        <Figure
          src="/blog/every-screen-will-be-screenshotted/before-grades-phone.png"
          alt="The Grades tab on a phone in November, with a tools box between the GWA and the first sem"
          caption={
            'Before. Nobody needs "Back up or clear your data" in their story.'
          }
          narrow
        />

        <p>
          It wasn&apos;t a bug. The page worked fine for the student using it.
          But a lot of people only ever see your app in someone else&apos;s
          screenshot, and I hadn&apos;t thought about them at all.
        </p>

        <p>We moved the box under the sems.</p>

        <Figure
          src="/blog/every-screen-will-be-screenshotted/after-grades-phone.png"
          alt="The Grades tab on a phone after the change, with the sems closer to the GWA"
          caption="After. The switch and the button are still there, but two more sems fit on the screen."
          narrow
        />

        <p>
          GradeSim already had a tab made for sharing. It&apos;s called Wrapped,
          and it makes a story card with your GWA on it. On a laptop, though,
          the card was taller than the window. You couldn&apos;t screenshot the
          thing we built for screenshots!
        </p>

        <Figure
          src="/blog/every-screen-will-be-screenshotted/before-wrapped-1280.png"
          alt="The Wrapped tab on a 1280 by 800 screen in November, with the card running past the bottom"
          caption="Before. The bottom of the card is off the screen."
        />

        <p>
          Now the card fits, and the options sit beside it. The card has a new
          design too, by Reann Vargas.
        </p>

        <Figure
          src="/blog/every-screen-will-be-screenshotted/now-wrapped-1280.png"
          alt="The Wrapped tab in December, with the whole card on the left and its options on the right"
          caption="After. The whole card is in the frame."
        />

        <p>
          You can also choose how much of your GWA goes on the card. 1.8750 can
          be 1.8x or 1.xx, or you can leave it out. Some people want to post
          that they survived the sem without posting the number.
        </p>

        <p>
          The planner had the same problem. A four-year plan is wide, and a
          screenshot can&apos;t scroll sideways. It has a compact view now.
        </p>

        <Figure
          src="/blog/every-screen-will-be-screenshotted/now-plan-1280.png"
          alt="The planner's compact view on a 1280 pixel wide screen, showing ten sems from first year to graduation"
          caption="Ten sems, from first year to graduation, in one screen."
        />

        <p>
          The Grades tab changed again after that. You can make the card right
          there without opening Wrapped.
        </p>

        <p>
          One thing still bugs me. On a phone, the GradeSim name scrolls away
          with the header. If you screenshot an older sem, nothing in the
          picture says where it came from.
        </p>

        <p>
          I wrote about{" "}
          <Link href="/blog/everyone-forgets-the-embed">link embeds</Link> last
          month, and this is the same mistake. You design the page for the
          person who has it open and forget about everyone who gets a picture of
          it.
        </p>

        <p>
          So before you ship a screen, screenshot it and send it to a friend
          with no explanation. If they ask what they&apos;re looking at, fix
          that first.
        </p>
      </article>
    </PageShell>
  );
}

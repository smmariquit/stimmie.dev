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
          When grades come out, UPLB students love posting their GWA. I work on{" "}
          <a href="https://gradesim.uplb.tools">GradeSim</a>, a grade calculator
          for UPLB. I only realized in November that people would be
          screenshotting our app for this. I took one myself to see how it
          looked. It was kinda embarrassing :(
        </p>

        <p>
          Under the GWA there was a By sem and By year switch, an &quot;Add or
          edit grades&quot; button and a box for backing up or clearing your
          data. Your actual grades only started more than halfway down the
          screen. (The grades here belong to a sample student, not me.)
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
          None of this was a bug. I just never thought about the people
          who&apos;d only ever see GradeSim in someone else&apos;s story.
        </p>

        <p>
          Moving that box below the sems was enough to fit two more sems on the
          screen.
        </p>

        <Figure
          src="/blog/every-screen-will-be-screenshotted/after-grades-phone.png"
          alt="The Grades tab on a phone after the change, with the sems closer to the GWA"
          caption="After, in November. This tab has changed again since then."
          narrow
        />

        <p>
          The funny part is that GradeSim already had a tab made for sharing.
          It&apos;s called Wrapped, basically a story card with your GWA on it.
          On a laptop the card was taller than the window. You couldn&apos;t
          screenshot the one thing we built for screenshots LMAO
        </p>

        <Figure
          src="/blog/every-screen-will-be-screenshotted/before-wrapped-1280.png"
          alt="The Wrapped tab on a 1280 by 800 screen in November, with the card running past the bottom"
          caption="Before, with the bottom of the card off the screen."
        />

        <p>
          The card fits on the screen now, with the options beside it. Reann
          Vargas also made a new design for the card!
        </p>

        <Figure
          src="/blog/every-screen-will-be-screenshotted/now-wrapped-1280.png"
          alt="The Wrapped tab in December, with the whole card on the left and its options on the right"
          caption="After. You can also make the card straight from the Grades tab."
        />

        <p>
          You don&apos;t have to show your whole GWA either. A 1.8750 can be
          1.8x or 1.xx, and Wrapped lets you show nothing at all. That last one
          is for people who just want to post that they survived the sem.
        </p>

        <p>
          The planner had the same problem because nobody&apos;s four-year plan
          fits on one screen. We made a compact view for it.
        </p>

        <Figure
          src="/blog/every-screen-will-be-screenshotted/now-plan-1280.png"
          alt="The planner's compact view on a 1280 pixel wide screen, showing nine sems and a midyear from first year to graduation"
          caption="Nine sems and a midyear, from first year to graduation."
        />

        <p>
          There&apos;s one thing we still haven&apos;t fixed. On a phone, the
          GradeSim name disappears once you scroll down. If you screenshot an
          older sem, nobody will know what app it&apos;s from.
        </p>

        <p>
          I keep forgetting how my stuff looks outside the app. I even wrote
          about it in{" "}
          <Link href="/blog/everyone-forgets-the-embed">
            my post about link embeds
          </Link>
          .
        </p>

        <p>
          Try sending a screenshot of your app to a friend with no explanation
          and see if they get it!
        </p>
      </article>
    </PageShell>
  );
}

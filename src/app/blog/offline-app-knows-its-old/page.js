import Link from "next/link";
import PageShell from "@/components/neo/PageShell";

const desc =
  "We made Room TBA work with no signal. Then we spent July to December on phones that were back online.";

export const metadata = {
  title: "An offline app has to know when it's old",
  description: desc,
  openGraph: {
    title: "An offline app has to know when it's old",
    description: desc,
    url: "https://stimmie.dev/blog/offline-app-knows-its-old",
    type: "article",
    images: [{ url: "/blog/offline-app-knows-its-old/cover.png" }],
  },
  twitter: {
    card: "summary_large_image",
    images: ["/blog/offline-app-knows-its-old/cover.png"],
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

export default function OfflineAppPage() {
  return (
    <PageShell
      title="An offline app has to know when it's old"
      current="/blog"
      maxWidth="52rem"
    >
      <p className="mb-4 text-base">
        <Link href="/blog">◄ back to blog</Link>
      </p>

      <article className="neo-prose">
        <p className="text-base neo-muted font-mono">December 2026</p>

        <p>
          <a href="https://room-tba.uplb.tools">Room TBA</a>{" "}
          helps UPLB students
          find their classrooms. The worst time for it to need internet is when
          you&apos;re already lost with no signal. That&apos;s why it saves a
          copy of itself on your phone the first time you open it.
        </p>

        <p>We&apos;ve been fixing that saved copy since July :(</p>

        <p>
          The first report was that the site was just blank white. Phones were
          opening an old saved page that asked for files we&apos;d already
          replaced on the server. Refreshing didn&apos;t help because the code
          that checks for updates was one of the things that couldn&apos;t load.
          Ken, who works on the app with me, was the one who figured that out.
          We moved the update check out of there and added an error card with a
          button for clearing the saved copy.
        </p>

        <Figure
          src="/blog/offline-app-knows-its-old/error-card-phone.webp"
          alt="The Room TBA error card on a phone, with a Reload button and a Clear saved copy and reload button"
          caption="The error card, as it looks now."
          narrow
        />

        <p>
          Then in September, people with a saved copy started getting that error
          card every time we deployed. The new version was taking over while the
          old page was still loading. So we made it ask you before switching.
        </p>

        <p>
          The card came back the very next night, this time for people with good
          internet. Room TBA runs a small database inside your browser. Its
          files were bigger than the 3 MB limit we&apos;d set for saving, so our
          offline copy didn&apos;t have a database in it. Every time we
          deployed, phones went looking for the old database files and they were
          already gone LMAO. Now your phone saves those files the first time the
          app uses them.
        </p>

        <p>
          We were also downloading the whole map app for people who never opened
          it. If you came from Google to read one 15 KB article on our wiki,
          we&apos;d download 87 files to your phone. That&apos;s 10.75 MB of
          your load gone. Sorry!! Now your phone only saves a copy if you open the map app.
        </p>

        <p>
          My favorite one is from October, when we tested the live site offline.
          The app had been saving 36 files and never used a single one of them.
          Our host adds a <code>?dpl=</code>{" "}
          tag to the address of every file.
          The saved files didn&apos;t have that tag, so they never matched. We
          hadn&apos;t noticed because Chrome was keeping its own copy, which
          made it look like our offline mode was working. We told the app to
          ignore the tag, and now the files match.
        </p>

        <p>
          In December, we found out that nobody was even seeing our &quot;new
          version&quot; message. It was attached to a status bar we&apos;d
          already taken out in a redesign. The version check we added after that
          was broken too. It kept answering with placeholder text instead of a
          version number. Both are fixed now.
        </p>

        <p>
          If I were to start over, I&apos;d build the updating part before
          saving anything on anyone&apos;s phone. I&apos;d also test it in the
          most annoying way possible. Open the app, deploy a new version, then
          open it again. Clear the browser&apos;s cache but keep the site&apos;s
          data, then turn off the Wi-Fi and see if it still opens. You won&apos;t catch most of these bugs on a laptop that just loaded the newest
          version.
        </p>

        <p>
          I still want offline mode. Most of the work has just been getting
          phones to update :(
        </p>
      </article>
    </PageShell>
  );
}

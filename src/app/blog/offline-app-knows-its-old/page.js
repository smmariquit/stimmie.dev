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
          <a href="https://room-tba.uplb.tools">Room TBA</a> helps UPLB students
          find their classrooms. It has to open even when you&apos;re lost with
          no signal. The first time you use it, it saves a copy of itself on
          your phone.
        </p>

        <p>We&apos;ve been fixing that copy since July.</p>

        <p>
          The first report was that the site was sometimes just blank white.
          Phones were opening an old saved page. That page wanted files
          we&apos;d already replaced on the server. Refreshing did nothing. The
          code that looks for updates was one of the things that couldn&apos;t
          load. Ken, who works on the app with me, figured that out. We moved
          the update check out of there and added an error card with a button
          that clears the saved copy.
        </p>

        <Figure
          src="/blog/offline-app-knows-its-old/error-card-phone.png"
          alt="The Room TBA error card on a phone, with a Reload button and a Clear saved copy and reload button"
          caption="The error card, as it looks now."
          narrow
        />

        <p>
          In September, people with a saved copy started getting that card every
          time we deployed. The new version was taking over while the old page
          was still loading. We made it ask you first.
        </p>

        <p>
          The card came back the next night, for people with good internet. Room
          TBA runs a small database in your browser. Its files were bigger than
          the 3 MB limit we&apos;d set. Our offline copy didn&apos;t have a
          database in it! We raised the limit to 12 MB that night. These days
          the limit is 5 MB. The database gets saved the first time the app uses
          it.
        </p>

        <p>
          We were also saving the app for people who never opened it. You&apos;d
          come from Google to read a 15 KB wiki article. We&apos;d download 87
          files to your phone. That&apos;s 10.75 MB of your data. Only the map
          app saves a copy now.
        </p>

        <p>
          In October we tested the live site offline. It had been saving 36
          files, about 4.7 MB. It wasn&apos;t using a single one. Our host adds
          a <code>?dpl=</code> tag to the address of every file it asks for. The
          saved files didn&apos;t have the tag. The app had looked fine because
          Chrome was keeping its own copy. The app ignores the tag now.
        </p>

        <p>
          In December we found out nobody was seeing our &quot;new version&quot;
          message. It was attached to a status bar that a redesign had taken off
          the screen. We fixed it and added a version check. On our host, the
          check answered with placeholder text instead of a version number. We
          fixed that too.
        </p>

        <p>
          The rooms go stale as well. If you leave the tab open for days, it
          checks for new data when you come back.
        </p>

        <p>
          If I started over, I&apos;d write the updating part first. Before
          saving anything on someone&apos;s phone, I&apos;d want to know how
          that phone finds out its copy is old. I&apos;d also want a button for
          when the copy is broken.
        </p>

        <p>
          I&apos;d also test it the annoying way. Open the app, deploy a new
          version and open it again. Then clear the browser&apos;s cache but
          keep the site&apos;s data. Turn off the Wi-Fi and see if it still
          opens. You won&apos;t catch most of these bugs on a laptop that just
          loaded the newest version.
        </p>

        <p>
          I still want offline mode. I just didn&apos;t expect most of the work
          to be about phones that are back online.
        </p>
      </article>
    </PageShell>
  );
}

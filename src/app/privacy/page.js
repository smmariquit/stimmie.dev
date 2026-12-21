import Link from "next/link";

export const metadata = {
  title: "Privacy Policy",
  description: "How stimmie.dev handles advertising, cookies and visitor data.",
};

export default function PrivacyPage() {
  return (
    <main className="max-w-2xl mx-auto px-4 py-10 pb-16">
      <Link
        href="/"
        className="text-sm opacity-60 hover:underline mb-8 inline-block"
      >
        ← back home
      </Link>

      <header className="mb-8">
        <p className="text-xs uppercase tracking-widest opacity-50">legal</p>
        <h1 className="text-2xl font-bold mt-1">Privacy Policy</h1>
        <p className="text-sm opacity-60 mt-2">Last updated: December 21, 2026</p>
      </header>

      <article className="space-y-5 text-sm leading-relaxed opacity-85">
        <section>
          <h2 className="text-base font-semibold mb-1">What this site is</h2>
          <p>
            stimmie.dev is a personal portfolio showcasing projects, talks, and
            writing. It is operated by Stimmie as an individual, not a company.
          </p>
        </section>

        <section>
          <h2 className="text-base font-semibold mb-1">Advertising and Google</h2>
          <p>
            This site uses Google AdSense, so Google is a third-party vendor on
            every page. Google and its partners use cookies and web beacons to
            show ads based on your visits to this site and other sites. Google&apos;s
            advertising cookies let it and its partners serve ads to you based on
            your visit to stimmie.dev and to other sites on the internet.
          </p>
          <p className="mt-2">
            You can opt out of personalized advertising in{" "}
            <a
              href="https://adssettings.google.com"
              target="_blank"
              rel="noopener noreferrer"
              className="underline"
            >
              Google Ads Settings
            </a>
            . You can also opt out of other vendors&apos; use of cookies for
            personalized advertising at{" "}
            <a
              href="https://www.aboutads.info"
              target="_blank"
              rel="noopener noreferrer"
              className="underline"
            >
              aboutads.info
            </a>
            . Google explains how it uses information from sites that use its
            services at{" "}
            <a
              href="https://policies.google.com/technologies/partner-sites"
              target="_blank"
              rel="noopener noreferrer"
              className="underline"
            >
              policies.google.com/technologies/partner-sites
            </a>
            .
          </p>
        </section>

        <section>
          <h2 className="text-base font-semibold mb-1">What else is collected</h2>
          <ul className="list-disc pl-5 space-y-1">
            <li>
              <strong>Visitor counter</strong>. The counter tallies
              visits through a hosted service at abacus.jasoncameron.dev. Your
              browser sends a request to that service, which can see your IP
              address. Your browser also stores today&apos;s date in local storage
              so a visit is counted once a day.
            </li>
            <li>
              <strong>Webring badge</strong>. The Travellings badge in the footer
              loads an image from travellings.cn, which can see the request.
            </li>
            <li>
              <strong>Hosting logs</strong>. The site is served by Cloudflare,
              which keeps standard request logs (IP address, user agent) for
              security and operations.
            </li>
            <li>
              <strong>Resume workshop form</strong>. If you submit the form on
              the resume workshop page, your name, contact details and notes are
              emailed to me through Resend. They aren&apos;t stored in a database
              on this site.
            </li>
          </ul>
        </section>

        <section>
          <h2 className="text-base font-semibold mb-1">What this site doesn&apos;t do</h2>
          <p>
            There are no user accounts, and the site sets no login cookies of its
            own. Links to GitHub, social
            profiles and project sites lead to services with their own privacy
            policies.
          </p>
        </section>

        <section>
          <h2 className="text-base font-semibold mb-1">Changes</h2>
          <p>The date above reflects the latest revision.</p>
        </section>

        <section>
          <h2 className="text-base font-semibold mb-1">Contact</h2>
          <p>
            Questions about this policy? Email{" "}
            <a href="mailto:semariquit@gmail.com" className="underline">
              semariquit@gmail.com
            </a>{" "}
            or see the <Link href="/contact" className="underline">contact page</Link>.
          </p>
        </section>
      </article>
    </main>
  );
}

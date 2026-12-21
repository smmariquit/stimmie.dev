// src/app/contact/page.js

import Link from "next/link";
import PageShell from "@/components/neo/PageShell";
import { socialCategories } from "@/data/socials";

export const metadata = {
  title: "Contact",
  description:
    "How to reach Stimmie about projects, speaking invitations, the resume workshop or this site.",
};

const connect = socialCategories
  .find((category) => category.label === "Connect")
  .links.filter((link) => link.href);

export default function ContactPage() {
  return (
    <PageShell title="~ contact ~" current="/contact" maxWidth="52rem">
      <div className="space-y-4 text-lg leading-relaxed">
        <p>
          The quickest way to reach me is email at{" "}
          <a href="mailto:semariquit@gmail.com">semariquit@gmail.com</a>.
        </p>
        <p>
          For a speaking invitation, mention the event, the date and the
          audience. For a project, tell me what you want built and when you need
          it. To book a resume review, use the form on the{" "}
          <Link href="/resume-workshop">resume workshop page</Link>.
        </p>
        <p>
          If a listing on the <Link href="/opportunities">opportunities page</Link>{" "}
          is wrong or out of date, email me and I&apos;ll fix it. Questions about
          ads or data are covered in the <Link href="/privacy">privacy policy</Link>.
        </p>
      </div>

      <h2 className="neo-section-title mt-6">elsewhere</h2>
      <ul className="list-disc pl-5 text-lg">
        {connect.map((link) => (
          <li key={link.name}>
            <a href={link.href} target="_blank" rel="noopener noreferrer">
              {link.name}
            </a>
          </li>
        ))}
      </ul>
    </PageShell>
  );
}

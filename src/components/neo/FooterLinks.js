import Link from "next/link";

const LINKS = [
  { href: "/about", label: "about" },
  { href: "/contact", label: "contact" },
  { href: "/privacy", label: "privacy" },
  { href: "/terms", label: "terms" },
];

export default function FooterLinks() {
  return (
    <nav aria-label="Site information" className="mb-3">
      {LINKS.map((link, index) => (
        <span key={link.href}>
          {index > 0 && <span aria-hidden="true"> · </span>}
          <Link href={link.href}>{link.label}</Link>
        </span>
      ))}
    </nav>
  );
}

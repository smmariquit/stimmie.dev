// src/app/layout.js

import { body, display } from "./fonts";
import "./globals.css";

export const metadata = {
  // Assumes deployment at https://stimmie.dev — update if different
  metadataBase: new URL("https://stimmie.dev"),
  title: {
    default: "Stimmie",
    template: "%s | Stimmie",
  },
  description:
    "Hi! I'm Stimmie, a software engineer with a lifelong passion for technology. Portfolio showcasing projects, talks, and experiences.",
  keywords: [
    "software engineer",
    "web developer",
    "data science",
    "portfolio",
    "Stimmie",
    "Philippines",
  ],
  authors: [{ name: "Stimmie", url: "https://stimmie.dev" }],
  creator: "Stimmie",
  icons: {
    icon: "/icon.png",
    shortcut: "/icon.png",
    apple: "/icon.png",
  },
  openGraph: {
    title: "Stimmie",
    description:
      "Hi! I'm Stimmie, a software engineer with a lifelong passion for technology. Portfolio showcasing projects, talks, and experiences.",
    url: "https://stimmie.dev",
    siteName: "Stimmie",
    locale: "en_US",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "Stimmie",
    description:
      "Hi! I'm Stimmie, a software engineer with a lifelong passion for technology.",
  },
  alternates: { canonical: "./" },
  other: { "google-adsense-account": "ca-pub-9785940474424207" },
  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
      "max-video-preview": -1,
      "max-image-preview": "large",
      "max-snippet": -1,
    },
  },
};

export const viewport = {
  themeColor: "#0a0a1a",
  width: "device-width",
  initialScale: 1,
  maximumScale: 5,
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <head>
        <link
          rel="alternate"
          type="application/rss+xml"
          title="stimmie.dev blog"
          href="https://stimmie.dev/rss.xml"
        />
      </head>
      <body className={`antialiased ${display.variable} ${body.variable}`}>
        {children}
      </body>
    </html>
  );
}

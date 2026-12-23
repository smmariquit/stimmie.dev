// Ads load only on pages with enough writing to carry them.
export default function AdSenseLoader() {
  return (
    <script
      async
      src="https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?client=ca-pub-9785940474424207"
      crossOrigin="anonymous"
    />
  );
}

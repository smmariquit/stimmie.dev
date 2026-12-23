import AdSenseLoader from "@/components/AdSenseLoader";

export default function BlogLayout({ children }) {
  return (
    <>
      <AdSenseLoader />
      {children}
    </>
  );
}

// src/app/page.js

import AdSenseLoader from "@/components/AdSenseLoader";
import { getSiteVersion } from "@/lib/changelog";
import { getAllMediaData } from "@/lib/media";
import HomeClient from "./HomeClient";

export const metadata = {
  title: "Home",
};

// Revalidate every 1 hour (3600 seconds)
export const revalidate = 3600;

export default async function Home() {
  const mediaData = await getAllMediaData();
  const version = getSiteVersion();

  return (
    <>
      <AdSenseLoader />
      <HomeClient mediaData={mediaData} version={version} />
    </>
  );
}

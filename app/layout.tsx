import type {Metadata} from "next";
import "@fontsource-variable/manrope";
import "./studio.css";

export const metadata: Metadata = {
  title: "ChronoMorph Studio",
  description: "An identity-preserving portrait workspace with local and cloud rendering.",
};
export default function RootLayout({children}: Readonly<{children: React.ReactNode}>) {
  return <html lang="en"><body>{children}</body></html>;
}

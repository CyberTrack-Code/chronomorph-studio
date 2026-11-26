import type { Metadata } from "next";
import "./studio.css";

export const metadata: Metadata = {
  title: "ChronoMorph Studio",
  description: "A private workspace for identity-preserving portrait simulations."
};

export default function Layout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}

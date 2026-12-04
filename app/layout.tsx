import type { Metadata } from "next";
import "@fontsource-variable/inter";
import "./globals.css";
import "./refinements.css";
export const metadata:Metadata={title:"SpectraLab — RF research studio",description:"Explore I/Q signals, investigate noise-aware modulation detection, and reproduce RF experiments."};
export default function Layout({children}:{children:React.ReactNode}){return <html lang="en"><body><a className="skip" href="#main">Skip to content</a>{children}</body></html>;}

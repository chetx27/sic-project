"use client";

import { MotionConfig } from "framer-motion";
import { useEffect } from "react";
import { applyTheme, loadSettings } from "@/lib/storage";

export function ThemeBoot({ children }: { children: React.ReactNode }) {
  useEffect(() => {
    const settings = loadSettings();
    applyTheme(settings.theme);
  }, []);

  return <MotionConfig reducedMotion="user">{children}</MotionConfig>;
}

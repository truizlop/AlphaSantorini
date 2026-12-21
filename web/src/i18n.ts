export type Locale = "en" | "es";

// Spanish when any preferred language of the device is Spanish ahead of
// English; `?lang=es|en` overrides it for testing and recordings.
function detect(): Locale {
  const forced = new URLSearchParams(location.search).get("lang");
  if (forced === "es" || forced === "en") return forced;
  for (const language of navigator.languages ?? [navigator.language]) {
    const base = language.toLowerCase().split("-")[0];
    if (base === "es") return "es";
    if (base === "en") return "en";
  }
  return "en";
}

export const locale: Locale = detect();
document.documentElement.lang = locale;

/** Pick the string (or any value) for the current locale. */
export function pick<T>(choices: Record<Locale, T>): T {
  return choices[locale];
}

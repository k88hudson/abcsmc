// Which of the main area's sections are collapsed, remembered across visits.

const KEY = "abcsmc-viewer:collapsed-sections";

// Browser storage is a convenience: any failure reads as nothing saved.
export function loadCollapsed(): string[] {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    if (Array.isArray(saved))
      return saved.filter((id) => typeof id === "string");
  } catch {
    // Nothing usable saved.
  }
  return [];
}

export function saveCollapsed(ids: string[]): void {
  try {
    if (ids.length === 0) localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, JSON.stringify(ids));
  } catch {
    // Not remembered next time.
  }
}

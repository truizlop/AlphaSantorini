import { pick } from "./i18n";

export function prepareInstallation(): void {
  if (import.meta.env.PROD && "serviceWorker" in navigator) {
    void navigator.serviceWorker.register(`${import.meta.env.BASE_URL}sw.js`, {
      type: "module", updateViaCache: "none",
    }).catch(error => console.warn("Offline installation unavailable.", error));
  }

  // Safari chooses an exact-size startup PNG when adding a Home Screen app.
  // Generate both orientations from the current display without maintaining
  // a device list or allocating launch images inside the installed game.
  if (!("standalone" in navigator) || navigator.standalone) return;
  const images = ["portrait", "landscape"].map(orientation => {
    const link = document.createElement("link");
    link.rel = "apple-touch-startup-image";
    link.media = `(orientation: ${orientation})`;
    document.head.append(link);
    return link;
  });

  let previous = "";
  function draw(): void {
    const short = Math.round(Math.min(screen.width, screen.height) * devicePixelRatio);
    const long = Math.round(Math.max(screen.width, screen.height) * devicePixelRatio);
    const key = `${short}x${long}`;
    if (!short || key === previous) return;
    previous = key;
    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d", { alpha: false });
    if (!context) return;
    const background = getComputedStyle(document.documentElement).backgroundColor;
    images.forEach((link, index) => {
      canvas.width = index ? long : short;
      canvas.height = index ? short : long;
      context.fillStyle = background;
      context.fillRect(0, 0, canvas.width, canvas.height);
      link.href = canvas.toDataURL("image/png");
      canvas.width = canvas.height = 0;
    });
  }

  const schedule = () => {
    if (window.requestIdleCallback) window.requestIdleCallback(draw);
    else window.setTimeout(draw, 0);
  };
  schedule();
  window.addEventListener("resize", schedule);
}

// ---------------------------------------------------------------------------
// "Add to Home Screen": Chromium can prompt directly; Safari (and every iOS
// browser) needs the share sheet, so there we show illustrated steps.

interface InstallPrompt extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

const DISMISSED = "install-dismissed";

// Chromium may offer installation before the board has loaded.
let early: InstallPrompt | null = null;
window.addEventListener("beforeinstallprompt", event => {
  event.preventDefault();
  early = event as InstallPrompt;
});
const icon = {
  share: `<svg viewBox="0 0 24 24"><path d="M12 3v12M7.5 7.5 12 3l4.5 4.5"/><path d="M8 10H6.5A1.5 1.5 0 0 0 5 11.5v8A1.5 1.5 0 0 0 6.5 21h11a1.5 1.5 0 0 0 1.5-1.5v-8a1.5 1.5 0 0 0-1.5-1.5H16"/></svg>`,
  more: `<svg viewBox="0 0 24 24"><circle cx="5.5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="18.5" cy="12" r="1.6"/></svg>`,
  add: `<svg viewBox="0 0 24 24"><rect x="3.5" y="3.5" width="17" height="17" rx="4.5"/><path d="M12 8v8M8 12h8"/></svg>`,
  safari: `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.5"/><path d="m15.5 8.5-2.2 4.8-4.8 2.2 2.2-4.8z"/></svg>`,
};

export function installed(): boolean {
  return matchMedia("(display-mode: standalone)").matches ||
    (navigator as Navigator & { standalone?: boolean }).standalone === true;
}

export function setupInstallButton(): void {
  if (installed()) return;
  const agent = navigator.userAgent;
  // iPadOS reports a Mac user agent; touch points tell them apart.
  const ios = /iPhone|iPad|iPod/.test(agent) || (/Macintosh/.test(agent) && navigator.maxTouchPoints > 1);
  // Social apps open links in their own web view, which can't install.
  const webview = /FBAN|FBAV|Instagram|TikTok|musical_ly|Line\/|Twitter|LinkedInApp|Snapchat/.test(agent);
  const pill = document.getElementById("install-pill")!;
  const menuButton = document.getElementById("menu-install")!;
  const dialog = document.getElementById("install-dialog") as HTMLDialogElement;
  let deferred: InstallPrompt | null = early;

  const text = pick({
    en: { pill: "Add to Home Screen", menu: "Add to Home Screen", dismiss: "Hide", close: "Close",
      title: "Install Santorini", lead: "Play full screen from your Home Screen, even offline.",
      share: `Tap <b>Share</b> ${icon.share} in the toolbar. If you don’t see it, tap <b>More</b> ${icon.more} first.`,
      add: `Choose <b>Add to Home Screen</b> ${icon.add}. You may need to scroll the list.`,
      done: "Tap <b>Add</b>. Santorini appears next to your apps.",
      webview: `Open this page in <b>Safari</b> ${icon.safari}: tap the menu of this app and choose <b>Open in browser</b>.`,
      note: "Free, and no App Store needed." },
    es: { pill: "Añadir a inicio", menu: "Añadir a la pantalla de inicio", dismiss: "Ocultar", close: "Cerrar",
      title: "Instala Santorini", lead: "Juega a pantalla completa desde tu pantalla de inicio, incluso sin conexión.",
      share: `Toca <b>Compartir</b> ${icon.share} en la barra. Si no lo ves, toca antes <b>Más</b> ${icon.more}.`,
      add: `Elige <b>Añadir a pantalla de inicio</b> ${icon.add}. Puede que tengas que bajar en la lista.`,
      done: "Toca <b>Añadir</b>. Santorini aparecerá junto a tus apps.",
      webview: `Abre esta página en <b>Safari</b> ${icon.safari}: toca el menú de esta app y elige <b>Abrir en el navegador</b>.`,
      note: "Gratis y sin pasar por la App Store." },
  });
  document.getElementById("install-label")!.textContent = text.pill;
  document.getElementById("menu-install-label")!.textContent = text.menu;
  document.getElementById("install-dismiss")!.setAttribute("aria-label", text.dismiss);
  document.getElementById("install-close")!.textContent = text.close;
  document.getElementById("install-title")!.textContent = text.title;
  document.getElementById("install-lead")!.textContent = text.lead;
  document.getElementById("install-note")!.textContent = text.note;
  const steps = webview ? [text.webview, text.share, text.add] : [text.share, text.add, text.done];
  document.getElementById("install-steps")!.innerHTML = steps.map(step => `<li><span>${step}</span></li>`).join("");

  const offer = (available: boolean) => {
    const hidden = localStorage.getItem(DISMISSED) === "1";
    pill.hidden = !available || hidden;
    menuButton.hidden = !available;
  };
  const install = async () => {
    if (deferred) {
      const prompt = deferred;
      deferred = null;
      await prompt.prompt();
      const { outcome } = await prompt.userChoice;
      if (outcome === "accepted") offer(false);
      return;
    }
    (document.getElementById("game-menu") as HTMLDialogElement).close();
    dialog.showModal();
  };

  document.getElementById("install-app")!.addEventListener("click", install);
  menuButton.addEventListener("click", install);
  document.getElementById("install-dismiss")!.addEventListener("click", () => {
    localStorage.setItem(DISMISSED, "1");
    pill.hidden = true;
  });
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
  });
  window.addEventListener("beforeinstallprompt", event => {
    deferred = event as InstallPrompt;
    offer(true);
  });
  window.addEventListener("appinstalled", () => offer(false));
  matchMedia("(display-mode: standalone)").addEventListener("change", () => offer(!installed()));
  // Safari never fires beforeinstallprompt: offer the guided steps instead.
  offer(ios || deferred !== null);
}

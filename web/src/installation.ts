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

document.addEventListener("DOMContentLoaded", () => {
  const primarySidebar = document.getElementById("pst-primary-sidebar");

  document.querySelectorAll(".primary-toggle").forEach((toggle) => {
    toggle.addEventListener(
      "click",
      (event) => {
        if (!window.matchMedia("(min-width: 992px)").matches || !primarySidebar) {
          return;
        }

        event.preventDefault();
        event.stopImmediatePropagation();
        primarySidebar.classList.toggle("pst-sidebar-hidden");
        toggle.blur();
      },
      true,
    );
  });

  // Resolve llms.txt against Sphinx's version-relative content root.
  const contentRoot = document.documentElement.getAttribute("data-content_root");
  if (contentRoot) {
    const llmsUrl = new URL("llms.txt", new URL(contentRoot, window.location.href)).href;
    document.querySelectorAll(".flagos-llms-url").forEach((code) => {
      code.textContent = llmsUrl;
    });
  }

  // Copy button handler
  document.querySelectorAll(".flagos-copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = btn.previousElementSibling;
      if (!code) return;
      navigator.clipboard.writeText(code.textContent.trim()).then(() => {
        const original = btn.textContent;
        btn.textContent = btn.closest(".flagos-banner-zh") ? "已复制" : "Copied";
        setTimeout(() => { btn.textContent = original; }, 1500);
      });
    });
  });
});

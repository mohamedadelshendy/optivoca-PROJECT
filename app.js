const REPOS = {
  optivoca: {
    label: "mohamedadelshendy/optivoca-PROJECT",
    baseUrl: "https://github.com/mohamedadelshendy/optivoca-PROJECT",
    branch: "main",
    tree: [
      {
        name: "egyptian banknotes",
        type: "dir",
        desc: "6 isolated RGBA PNG assets (50, 100 & 200 EGP, obverse/reverse)",
        children: [
          { name: "50 le.png", type: "file", desc: "50 EGP obverse PNG" },
          { name: "50le.png", type: "file", desc: "50 EGP reverse PNG" },
          { name: "100 le.png", type: "file", desc: "100 EGP obverse PNG" },
          { name: "100le.png", type: "file", desc: "100 EGP reverse PNG" },
          { name: "200 le.png", type: "file", desc: "200 EGP obverse PNG" },
          { name: "200le.png", type: "file", desc: "200 EGP reverse PNG" }
        ]
      },
      {
        name: "charts of training",
        type: "dir",
        desc: "Training evaluation curves & diagnostic screenshots",
        children: [
          { name: "image.png", type: "file", desc: "Training chart" },
          { name: "image copy.png", type: "file", desc: "Training chart" },
          { name: "image copy 2.png", type: "file", desc: "Training chart" },
          { name: "image copy 3.png", type: "file", desc: "Training chart" },
          { name: "Screenshot 2026-10-16 222820.png", type: "file", desc: "Training metrics screenshot" }
        ]
      },
      {
        name: "project website",
        type: "dir",
        desc: "Static technical documentation & GitHub Pages site",
        children: [
          {
            name: "charts",
            type: "dir",
            desc: "YOLO11x training curves, Val/Test metrics & confusion matrices",
            children: [
              { name: "training_curves.png", type: "file", desc: "100-epoch training/val loss & mAP curves" },
              { name: "val_test_metrics.png", type: "file", desc: "Kaggle Tesla T4 Val (96.94%) & Test (95.80%) breakdown" },
              { name: "confusion_matrix_1.png", type: "file", desc: "Confusion matrix (Run 1)" },
              { name: "confusion_matrix_2.png", type: "file", desc: "Confusion matrix (Run 2)" },
              { name: "confusion_matrix_3.png", type: "file", desc: "Confusion matrix (Baseline split)" }
            ]
          },
          { name: "index.html", type: "file", desc: "Technical documentation & architecture page" },
          { name: "styles.css", type: "file", desc: "Responsive light/dark documentation styles" },
          { name: "app.js", type: "file", desc: "Interactive GitHub file tree, search & theme logic" }
        ]
      },
      {
        name: "runs",
        type: "dir",
        desc: "Runtime output root (weights/images gitignored; audio bridge tracked)",
        children: [
          {
            name: "detect",
            type: "dir",
            desc: "Inference output directory",
            children: [
              {
                name: "predict",
                type: "dir",
                desc: "Annotated predictions & gTTS MP3 output folder",
                children: [
                  { name: "auto_esp_audio.py", type: "file", desc: "Watchdog MP3 -> FFmpeg PCM -> Pico 2 W Serial uploader (921600 baud)" }
                ]
              }
            ]
          }
        ]
      },
      { name: "download_backgrounds.py", type: "file", desc: "Picsum/Unsplash fetcher + 5 procedural surface generators" },
      { name: "generate_dataset.py", type: "file", desc: "3D homography, drop shadows, sheen/crease & YOLO label synthesizer" },
      { name: "visualize_dataset.py", type: "file", desc: "Renders YOLO ground-truth boxes for visual QA" },
      { name: "train_yolo.py", type: "file", desc: "Local YOLO11/YOLOv8 trainer, val/test evaluator & ONNX exporter" },
      { name: "train_colab.py", type: "file", desc: "Google Colab GPU training script with Drive backup" },
      { name: "train_kaggle.py", type: "file", desc: "Kaggle Dual-T4 DDP trainer & /kaggle/working exporter" },
      { name: "Egyptian_Banknotes_YOLO_Colab.ipynb", type: "file", desc: "End-to-end Google Colab notebook" },
      { name: "Egyptian_Banknotes_YOLO_Kaggle.ipynb", type: "file", desc: "Self-healing Kaggle GPU T4 x2 notebook" },
      { name: "create_colab_notebook.py", type: "file", desc: "Generates Egyptian_Banknotes_YOLO_Colab.ipynb" },
      { name: "create_kaggle_notebook.py", type: "file", desc: "Generates Egyptian_Banknotes_YOLO_Kaggle.ipynb" },
      { name: "package_for_colab.py", type: "file", desc: "Builds lightweight 15MB bundle or full dataset zip" },
      { name: "infer.py", type: "file", desc: "Image, folder, --watch daemon & gTTS cash-counter inference" },
      { name: "ip_camera_counter.py", type: "file", desc: "Zero-latency threaded 30+ FPS IP camera/webcam counter HUD" },
      { name: "pull_photos.py", type: "file", desc: "Polls Raspberry Pi Pico 2 W HTTP /status & /photo into my_photos/" },
      { name: "esp code.h", type: "file", desc: "Microcontroller LittleFS + RingBuffer + Bluetooth audio firmware (Pico 2 W)" },
      { name: "desktop-receiver.exe", type: "file", desc: "Compiled Rust TCP/UDP Wi-Fi hotspot image receiver binary" },
      { name: "requirements.txt", type: "file", desc: "Core Python dependencies (ultralytics, torch, opencv, gTTS, etc.)" },
      { name: "runcodes.txt", type: "file", desc: "Quick inference CLI reference commands" },
      { name: "technologies.md", type: "file", desc: "Technology stack summary" },
      { name: "README.md", type: "file", desc: "Full pipeline documentation & setup guide" },
      { name: ".gitignore", type: "file", desc: "Excludes datasets/, *.zip, *.pt, *.onnx, backgrounds/, media runs" }
    ]
  },
  optiapp: {
    label: "mohamedadelshendy/optiapp",
    baseUrl: "https://github.com/mohamedadelshendy/optiapp",
    branch: "main",
    tree: [
      {
        name: ".github",
        type: "dir",
        desc: "GitHub Actions automation",
        children: [
          {
            name: "workflows",
            type: "dir",
            desc: "CI/CD workflow definitions",
            children: [
              { name: "build.yml", type: "file", desc: "Builds desktop-receiver.exe & app-release.apk and publishes Releases" }
            ]
          }
        ]
      },
      {
        name: "desktop-receiver",
        type: "dir",
        desc: "Asynchronous Rust TCP/UDP image receiver",
        children: [
          {
            name: "src",
            type: "dir",
            desc: "Rust source code",
            children: [
              { name: "main.rs", type: "file", desc: "Tokio UDP (:8888) discovery + TCP (:8080) image server" }
            ]
          },
          { name: "Cargo.toml", type: "file", desc: "Crate manifest (tokio, clap, serde, chrono, toml, LTO release)" },
          { name: "config.example.toml", type: "file", desc: "Example receiver port & output directory configuration" }
        ]
      },
      {
        name: "mobile-app",
        type: "dir",
        desc: "Voice-first Flutter Android application",
        children: [
          {
            name: "android",
            type: "dir",
            desc: "Android platform configuration",
            children: [
              {
                name: "app",
                type: "dir",
                desc: "Android app module",
                children: [
                  {
                    name: "src",
                    type: "dir",
                    desc: "Source directory",
                    children: [
                      {
                        name: "main",
                        type: "dir",
                        desc: "Main source set",
                        children: [
                          { name: "AndroidManifest.xml", type: "file", desc: "Camera, mic, Wi-Fi & network permissions" }
                        ]
                      }
                    ]
                  }
                ]
              }
            ]
          },
          {
            name: "lib",
            type: "dir",
            desc: "Flutter Dart application code",
            children: [
              {
                name: "services",
                type: "dir",
                desc: "Transport & audio feedback services",
                children: [
                  { name: "chime_generator.dart", type: "file", desc: "Accessible audio chime generator" },
                  { name: "hotspot_transport.dart", type: "file", desc: "UDP discovery & TCP image upload over local Wi-Fi hotspot" }
                ]
              },
              { name: "main.dart", type: "file", desc: "Voice-controlled camera UI & TTS/STT loop" }
            ]
          },
          {
            name: "test",
            type: "dir",
            desc: "Flutter test suite",
            children: [
              { name: "widget_test.dart", type: "file", desc: "Widget smoke test" }
            ]
          },
          { name: "pubspec.yaml", type: "file", desc: "Dependencies (camera, flutter_tts, speech_to_text, compress)" },
          { name: "analysis_options.yaml", type: "file", desc: "Dart analyzer lint rules" }
        ]
      },
      { name: "README.md", type: "file", desc: "Firewall rules, architecture & receiver CLI guide" },
      { name: ".gitignore", type: "file", desc: "Rust target/ & Flutter build/ exclusions" }
    ]
  }
};

let activeRepoKey = "optivoca";
let collapsedFolders = new Set();

function buildGitHubUrl(repo, pathSegments, isDir) {
  const encodedPath = pathSegments.map((seg) => encodeURIComponent(seg)).join("/");
  const kind = isDir ? "tree" : "blob";
  return `${repo.baseUrl}/${kind}/${repo.branch}/${encodedPath}`;
}

function countFiles(nodes) {
  let total = 0;
  for (const node of nodes) {
    if (node.type === "file") {
      total += 1;
    } else if (node.children) {
      total += countFiles(node.children);
    }
  }
  return total;
}

function filterTree(nodes, query) {
  if (!query) return nodes;
  const q = query.toLowerCase();
  const result = [];
  for (const node of nodes) {
    const selfMatch =
      node.name.toLowerCase().includes(q) ||
      (node.desc && node.desc.toLowerCase().includes(q));
    if (node.type === "file") {
      if (selfMatch) result.push(node);
    } else {
      const filteredChildren = filterTree(node.children || [], query);
      if (selfMatch || filteredChildren.length > 0) {
        result.push({
          ...node,
          children: selfMatch && filteredChildren.length === 0 ? node.children : filteredChildren
        });
      }
    }
  }
  return result;
}

function renderNodes(nodes, repo, parentPath, isRoot, forceExpand) {
  const ul = document.createElement("ul");
  ul.className = isRoot ? "tree-list root-list" : "tree-list";

  for (const node of nodes) {
    const currentPath = [...parentPath, node.name];
    const pathKey = `${activeRepoKey}:${currentPath.join("/")}`;
    const isDir = node.type === "dir";
    const isCollapsed = !forceExpand && collapsedFolders.has(pathKey);

    const li = document.createElement("li");
    li.className = "tree-item";

    const row = document.createElement("div");
    row.className = "tree-row";

    const left = document.createElement("div");
    left.className = "tree-left";

    if (isDir) {
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "folder-toggle";
      toggle.textContent = isCollapsed ? "[+]" : "[-]";
      toggle.setAttribute("aria-label", `${isCollapsed ? "Expand" : "Collapse"} ${node.name}`);
      toggle.addEventListener("click", () => {
        if (collapsedFolders.has(pathKey)) {
          collapsedFolders.delete(pathKey);
        } else {
          collapsedFolders.add(pathKey);
        }
        renderTree();
      });
      left.appendChild(toggle);
    } else {
      const spacer = document.createElement("span");
      spacer.className = "folder-toggle";
      spacer.textContent = "·";
      left.appendChild(spacer);
    }

    const link = document.createElement("a");
    link.href = buildGitHubUrl(repo, currentPath, isDir);
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.className = isDir ? "tree-link is-folder" : "tree-link";
    link.textContent = isDir ? `${node.name}/` : node.name;
    left.appendChild(link);

    const desc = document.createElement("span");
    desc.className = "tree-desc";
    desc.textContent = node.desc || "";

    row.appendChild(left);
    row.appendChild(desc);
    li.appendChild(row);

    if (isDir && node.children && node.children.length > 0 && !isCollapsed) {
      li.appendChild(renderNodes(node.children, repo, currentPath, false, forceExpand));
    }

    ul.appendChild(li);
  }

  return ul;
}

function collectAllFolderKeys(nodes, repoKey, parentPath = []) {
  const keys = [];
  for (const node of nodes) {
    if (node.type === "dir") {
      const currentPath = [...parentPath, node.name];
      keys.push(`${repoKey}:${currentPath.join("/")}`);
      if (node.children) {
        keys.push(...collectAllFolderKeys(node.children, repoKey, currentPath));
      }
    }
  }
  return keys;
}

function renderTree() {
  const repo = REPOS[activeRepoKey];
  const query = document.getElementById("tree-search").value.trim();
  const filtered = filterTree(repo.tree, query);
  const container = document.getElementById("tree-container");
  const repoLinkEl = document.getElementById("tree-repo-link");
  const countEl = document.getElementById("tree-count");

  repoLinkEl.innerHTML = `Repository: <a href="${repo.baseUrl}" target="_blank" rel="noopener noreferrer"><strong>${repo.label}</strong></a> (branch: <code>${repo.branch}</code>)`;
  const visibleFiles = countFiles(filtered);
  const totalFiles = countFiles(repo.tree);
  countEl.textContent = query ? `Showing ${visibleFiles} of ${totalFiles} files` : `${totalFiles} tracked files`;

  container.innerHTML = "";
  if (filtered.length === 0) {
    container.innerHTML = `<div class="muted">No files matched "<code>${query.replace(/</g, "&lt;")}</code>".</div>`;
    return;
  }

  container.appendChild(renderNodes(filtered, repo, [], true, Boolean(query)));
}

function initInteractions() {
  // Repo tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      activeRepoKey = btn.dataset.repo;
      renderTree();
    });
  });

  // Search filter
  document.getElementById("tree-search").addEventListener("input", renderTree);

  // Expand / Collapse all
  document.getElementById("expand-all-btn").addEventListener("click", () => {
    const keys = collectAllFolderKeys(REPOS[activeRepoKey].tree, activeRepoKey);
    keys.forEach((k) => collapsedFolders.delete(k));
    renderTree();
  });

  document.getElementById("collapse-all-btn").addEventListener("click", () => {
    const keys = collectAllFolderKeys(REPOS[activeRepoKey].tree, activeRepoKey);
    keys.forEach((k) => collapsedFolders.add(k));
    renderTree();
  });

  // Copy CLI buttons
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const text = btn.dataset.copy || "";
      try {
        await navigator.clipboard.writeText(text);
        const orig = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = orig;
        }, 1400);
      } catch {
        btn.textContent = "Select & Copy";
      }
    });
  });

  // Theme toggle
  const savedTheme = localStorage.getItem("optivoca-theme");
  if (savedTheme === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
  }
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const next = isDark ? "light" : "dark";
    if (next === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    localStorage.setItem("optivoca-theme", next);
  });

  // Mobile nav drawer toggle
  const mobileBtn = document.getElementById("mobile-nav-btn");
  const primaryNav = document.getElementById("primary-nav");
  if (mobileBtn && primaryNav) {
    mobileBtn.addEventListener("click", () => {
      const open = primaryNav.classList.toggle("is-open");
      mobileBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
    primaryNav.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        primaryNav.classList.remove("is-open");
        mobileBtn.setAttribute("aria-expanded", "false");
      });
    });
  }

  // Training chart lightbox
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxTitle = document.getElementById("lightbox-title");
  const lightboxClose = document.getElementById("lightbox-close");
  const closeLightbox = () => {
    if (!lightbox) return;
    lightbox.hidden = true;
    lightboxImg.src = "";
  };
  document.querySelectorAll("[data-zoom-src]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!lightbox) return;
      lightboxImg.src = btn.dataset.zoomSrc;
      lightboxImg.alt = btn.dataset.zoomTitle || "Chart preview";
      lightboxTitle.textContent = btn.dataset.zoomTitle || "Chart preview";
      lightbox.hidden = false;
    });
  });
  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target.classList.contains("lightbox-backdrop")) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !lightbox.hidden) closeLightbox();
    });
  }

  renderTree();
}

document.addEventListener("DOMContentLoaded", initInteractions);

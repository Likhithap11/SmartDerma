import JSZip from "jszip";

const RAW_PROJECT_FILES = import.meta.glob(
  [
    "/backend/**/*.py",
    "/backend/Dockerfile",
    "/ml/**/*.py",
    "/src/**/*.ts",
    "/src/**/*.tsx",
    "/src/**/*.css",
    "/requirements.txt",
    "/README.md",
    "/docker-compose.yml",
    "/index.html",
    "/package.json",
    "/tsconfig.json",
    "/vite.config.ts",
    "/metadata.json",
    "/.env.example",
  ],
  { query: "?raw", import: "default", eager: true }
) as Record<string, string>;

export async function downloadSmartDermaSourceZip(): Promise<number> {
  const zip = new JSZip();
  const root = zip.folder("smartderma");
  if (!root) throw new Error("Failed to initialize zip archive.");

  let fileCount = 0;
  for (const [absPath, content] of Object.entries(RAW_PROJECT_FILES)) {
    const relPath = absPath.replace(/^\/+/, "");
    root.file(relPath, content);
    fileCount += 1;
  }

  root.file("models/weights/.gitkeep", "# Place unet_best.pth and classifier_best.pth here.\n");
  root.file("data/.gitkeep", "# Place ISIC 2018 Task 1 and Task 3 datasets here.\n");
  root.file("outputs/evaluation/.gitkeep", "# Evaluation artifacts from ml/evaluate.py.\n");

  const blob = await zip.generateAsync({ type: "blob" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "smartderma-complete-source.zip";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);

  return fileCount;
}

document.addEventListener("DOMContentLoaded", function () {
  var imageInput = document.getElementById("image");
  var fileName = document.getElementById("file-name");
  var fileHint = document.getElementById("file-hint");
  var previewWrap = document.getElementById("preview-wrap");
  var preview = document.getElementById("image-preview");
  var uploadZone = document.querySelector(".upload-zone");

  if (!imageInput || !uploadZone) return;

  var previewUrl;
  imageInput.addEventListener("change", function () {
    var file = imageInput.files && imageInput.files[0];
    if (!file) return;
    fileName.textContent = file.name;
    fileHint.textContent = (file.size / (1024 * 1024)).toFixed(2) + " MB · selected for local processing";
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    previewWrap.hidden = false;
  });

  uploadZone.addEventListener("dragover", function (event) {
    event.preventDefault();
    uploadZone.classList.add("dragover");
  });
  uploadZone.addEventListener("dragleave", function () {
    uploadZone.classList.remove("dragover");
  });
  uploadZone.addEventListener("drop", function (event) {
    event.preventDefault();
    uploadZone.classList.remove("dragover");
    if (!event.dataTransfer.files.length) return;
    imageInput.files = event.dataTransfer.files;
    imageInput.dispatchEvent(new Event("change", { bubbles: true }));
  });
});

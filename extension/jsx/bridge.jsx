/**
 * bridge.jsx — ExtendScript for Adobe Bridge
 * ─────────────────────────────────────────────
 * These functions are called from main.js via CSInterface.evalScript().
 * They have direct access to Bridge's internal object model.
 */

/**
 * Returns the path of the currently active folder in Bridge.
 * Returns empty string if no folder is open.
 */
function getCurrentFolder() {
    try {
        var nav = app.document.navBar;
        if (nav && nav.folder) {
            return nav.folder.fsName;
        }
        // Fallback: try the document's current container
        var doc = app.document;
        if (doc && doc.presentationMode === "browser") {
            var thumb = doc.thumbnail;
            if (thumb) {
                var p = thumb.spec.fsName;
                // If it's a file, return its parent folder
                var f = new File(p);
                if (f.exists) return f.parent.fsName;
                var d = new Folder(p);
                if (d.exists) return d.fsName;
            }
        }
        return "";
    } catch (e) {
        return "";
    }
}

/**
 * Returns the paths of all currently selected files/thumbnails in Bridge.
 * Returns a JSON string array (easier to pass across the script boundary).
 */
function getSelectedFilePaths() {
    try {
        var sel = app.document.selections;
        var paths = [];
        for (var i = 0; i < sel.length; i++) {
            var spec = sel[i].spec;
            if (spec) {
                paths.push(spec.fsName);
            }
        }
        return JSON.stringify(paths);
    } catch (e) {
        return "[]";
    }
}

/**
 * Returns the folder containing the currently selected items.
 */
function getSelectionFolder() {
    try {
        var sel = app.document.selections;
        if (sel && sel.length > 0) {
            var spec = sel[0].spec;
            if (spec) {
                var f = new File(spec.fsName);
                return f.parent.fsName;
            }
        }
        return getCurrentFolder();
    } catch (e) {
        return getCurrentFolder();
    }
}

/**
 * Tell Bridge to re-read metadata from disk for files in the given folder.
 * Call this after tagging completes so Bridge shows the new keywords immediately.
 */
function refreshFolderMetadata(folderPath) {
    try {
        var folder = new Folder(folderPath);
        if (folder.exists) {
            // Force Bridge to re-cache thumbnails and metadata for this folder
            app.document.thumbnailCacheDir = folder;
            app.document.visibleThumbnails; // trigger refresh
        }
        return "ok";
    } catch (e) {
        return "error: " + e.message;
    }
}

/**
 * Navigate Bridge to a specific folder.
 */
function navigateToFolder(folderPath) {
    try {
        var folder = new Folder(folderPath);
        if (folder.exists) {
            app.document.thumbnail = new Thumbnail(folder);
        }
        return "ok";
    } catch (e) {
        return "error: " + e.message;
    }
}

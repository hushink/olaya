#[cfg(feature = "hub")]
use std::collections::HashMap;
#[cfg(feature = "hub")]
use std::io::{IsTerminal, Read, Write};
use std::net::ToSocketAddrs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "hub")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(feature = "hub")]
use std::sync::mpsc::RecvTimeoutError;
#[cfg(feature = "hub")]
use std::time::{Duration, Instant};

use olaya_core::{ManifestStore, RepoManifest, RuntimeError, StoreError};
#[cfg(feature = "hub")]
use sha2::{Digest, Sha256};

use crate::store::Store;

/// Default Hugging Face endpoint used for model downloads.
pub const DEFAULT_HF_ENDPOINT: &str = "https://hf-mirror.com";
/// Default idle/read timeout for downloads, in seconds.
pub const DEFAULT_DOWNLOAD_TIMEOUT_SECS: u64 = 60;
/// Default TCP connect timeout for downloads, in seconds.
pub const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 15;
/// Default retry count for failed HTTP transfers.
pub const DEFAULT_DOWNLOAD_RETRIES: u32 = 5;
/// Maximum size of a repository's `olaya.manifest.json`.
const MAX_REPO_MANIFEST_BYTES: u64 = 8 * 1024 * 1024;

/// Where models, downloads, and staging live.
#[derive(Clone, PartialEq, Eq)]
pub struct HubConfig {
    /// Materialized model directories.
    pub models_dir: PathBuf,
    /// Resume sidecars, Hub caches, and the optional content cache.
    pub cache_dir: PathBuf,
    /// Per-task download staging before verified files move into `models_dir`.
    pub tmp_dir: PathBuf,
    /// Content-addressed OCI manifest/blob store.
    pub store_dir: PathBuf,
    /// Refuse every network access.
    pub offline: bool,
    /// Hugging Face endpoint. Defaults to `https://hf-mirror.com`; set
    /// `HF_ENDPOINT=https://huggingface.co` to use the official endpoint.
    pub hf_endpoint: Option<String>,
    /// ModelScope endpoint override.
    pub modelscope_endpoint: Option<String>,
    /// HTTP/SOCKS proxy for Hub requests. `Some("")` explicitly disables
    /// ambient proxy environment variables; `None` keeps reqwest's behavior.
    pub proxy: Option<String>,
    /// Comma-separated hosts that bypass `proxy`.
    pub no_proxy: Option<String>,
    /// Allow manifests to reference loopback, private, or link-local network
    /// endpoints. Disabled by default to limit SSRF from untrusted manifests.
    pub allow_private_network: bool,
    /// Idle/read timeout for download requests, in seconds.
    pub download_timeout_secs: u64,
    /// TCP connect timeout for download requests, in seconds.
    pub connect_timeout_secs: u64,
    /// Retry attempts for failed HTTP transfers.
    pub download_retries: u32,
}

impl std::fmt::Debug for HubConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HubConfig")
            .field("models_dir", &self.models_dir)
            .field("cache_dir", &self.cache_dir)
            .field("tmp_dir", &self.tmp_dir)
            .field("store_dir", &self.store_dir)
            .field("offline", &self.offline)
            .field("hf_endpoint", &self.hf_endpoint.as_deref().map(redact_url))
            .field(
                "modelscope_endpoint",
                &self.modelscope_endpoint.as_deref().map(redact_url),
            )
            .field("proxy", &self.proxy.as_deref().map(redact_url))
            .field("no_proxy", &self.no_proxy)
            .field("allow_private_network", &self.allow_private_network)
            .field("download_timeout_secs", &self.download_timeout_secs)
            .field("connect_timeout_secs", &self.connect_timeout_secs)
            .field("download_retries", &self.download_retries)
            .finish()
    }
}

impl Default for HubConfig {
    fn default() -> Self {
        let root = default_root();
        Self {
            models_dir: root.join("models"),
            cache_dir: root.join("cache"),
            tmp_dir: root.join("tmp"),
            store_dir: root.join("store"),
            offline: false,
            hf_endpoint: Some(DEFAULT_HF_ENDPOINT.to_owned()),
            modelscope_endpoint: None,
            proxy: None,
            no_proxy: None,
            allow_private_network: false,
            download_timeout_secs: DEFAULT_DOWNLOAD_TIMEOUT_SECS,
            connect_timeout_secs: DEFAULT_CONNECT_TIMEOUT_SECS,
            download_retries: DEFAULT_DOWNLOAD_RETRIES,
        }
    }
}

/// `~/.olaya`, or `$OLAYA_HOME` when set.
pub fn default_root() -> PathBuf {
    if let Some(root) = std::env::var_os("OLAYA_HOME") {
        let root = PathBuf::from(root);
        if !root.as_os_str().is_empty() {
            return root;
        }
    }
    directories::BaseDirs::new()
        .map(|dirs| dirs.home_dir().join(".olaya"))
        .unwrap_or_else(|| PathBuf::from(".olaya"))
}

impl HubConfig {
    /// Read `OLAYA_MODELS_DIR`, `OLAYA_CACHE_DIR`, `OLAYA_TMP_DIR`,
    /// `OLAYA_STORE_DIR`, `OLAYA_OFFLINE`, `HF_ENDPOINT`,
    /// `MODELSCOPE_ENDPOINT`, and `OLAYA_PROXY` over the defaults. Flags and
    /// config files take precedence at the CLI layer.
    pub fn from_env() -> Self {
        let mut config = Self::default();
        config.apply_env();
        config
    }

    /// Overlay the `OLAYA_*` / `HF_ENDPOINT` environment variables onto the
    /// current configuration.
    pub fn apply_env(&mut self) {
        if let Some(path) = non_empty_env("OLAYA_MODELS_DIR") {
            self.models_dir = PathBuf::from(path);
        }
        if let Some(path) = non_empty_env("OLAYA_CACHE_DIR") {
            self.cache_dir = PathBuf::from(path);
        }
        if let Some(path) = non_empty_env("OLAYA_TMP_DIR") {
            self.tmp_dir = PathBuf::from(path);
        }
        if let Some(path) = non_empty_env("OLAYA_STORE_DIR") {
            self.store_dir = PathBuf::from(path);
        }
        if let Some(endpoint) = non_empty_env("HF_ENDPOINT") {
            self.hf_endpoint = Some(endpoint.to_string_lossy().into_owned());
        }
        if let Some(endpoint) = non_empty_env("MODELSCOPE_ENDPOINT") {
            self.modelscope_endpoint = Some(endpoint.to_string_lossy().into_owned());
        }
        if let Some(proxy) = non_empty_env("OLAYA_PROXY") {
            self.proxy = Some(proxy.to_string_lossy().into_owned());
        }
        if let Some(hosts) = non_empty_env("OLAYA_NO_PROXY") {
            self.no_proxy = Some(hosts.to_string_lossy().into_owned());
        }
        if let Some(allow) = env_bool("OLAYA_ALLOW_PRIVATE_NETWORK") {
            self.allow_private_network = allow;
        }
        if let Some(seconds) = env_u64("OLAYA_DOWNLOAD_TIMEOUT_SECS") {
            self.download_timeout_secs = seconds;
        }
        if let Some(seconds) = env_u64("OLAYA_CONNECT_TIMEOUT_SECS") {
            self.connect_timeout_secs = seconds;
        }
        if let Some(retries) = env_u32("OLAYA_DOWNLOAD_RETRIES") {
            self.download_retries = retries;
        }
        if let Some(offline) = env_bool("OLAYA_OFFLINE") {
            self.offline = offline;
        }
    }

    /// Reject layouts where a disposable cache/staging directory overlaps a
    /// model or blob directory. Deleting the former must never be able to
    /// remove the latter.
    pub fn validate_layout(&self) -> Result<(), RuntimeError> {
        if self.download_timeout_secs == 0 || self.download_timeout_secs > 86_400 {
            return Err(RuntimeError::Storage {
                message: "[hub].download_timeout_secs must be between 1 and 86400".to_owned(),
            });
        }
        if self.connect_timeout_secs == 0 || self.connect_timeout_secs > 3_600 {
            return Err(RuntimeError::Storage {
                message: "[hub].connect_timeout_secs must be between 1 and 3600".to_owned(),
            });
        }
        for (label, endpoint) in [
            ("hf_endpoint", self.hf_endpoint.as_deref()),
            ("modelscope_endpoint", self.modelscope_endpoint.as_deref()),
        ] {
            if let Some(endpoint) = endpoint {
                let endpoint = endpoint.trim();
                let valid = endpoint.split_once("://").is_some_and(|(scheme, rest)| {
                    !rest.is_empty()
                        && (scheme.eq_ignore_ascii_case("http")
                            || scheme.eq_ignore_ascii_case("https"))
                });
                if !valid {
                    return Err(RuntimeError::Storage {
                        message: format!("[hub].{label} must be an absolute http or https URL"),
                    });
                }
            }
        }
        let models = normalized_absolute(&self.models_dir)?;
        let store = normalized_absolute(&self.store_dir)?;
        let cache = normalized_absolute(&self.cache_dir)?;
        let tmp = normalized_absolute(&self.tmp_dir)?;
        for (label, path) in [("models_dir", &models), ("store_dir", &store)] {
            for (disposable, disposable_path) in [("cache_dir", &cache), ("tmp_dir", &tmp)] {
                if paths_overlap(path, disposable_path) {
                    return Err(RuntimeError::Storage {
                        message: format!(
                            "[hub].{disposable} ({}) must not overlap [hub].{label} ({}); \
                             deleting cache or staging would remove downloaded data",
                            disposable_path.display(),
                            path.display()
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    pub fn ensure_dirs(&self) -> Result<(), RuntimeError> {
        self.validate_layout()?;
        for (label, path) in [
            ("models", &self.models_dir),
            ("cache", &self.cache_dir),
            ("tmp", &self.tmp_dir),
            ("store", &self.store_dir),
        ] {
            std::fs::create_dir_all(path).map_err(|error| RuntimeError::Storage {
                message: format!(
                    "cannot create {label} directory {}: {error}",
                    path.display()
                ),
            })?;
        }
        Ok(())
    }

    /// The directory a model's files live in.
    pub fn model_dir(&self, name: &str) -> PathBuf {
        self.models_dir.join(name)
    }

    pub fn store_root(&self) -> &Path {
        &self.store_dir
    }
}

fn non_empty_env(key: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(key).filter(|value| !value.is_empty())
}

fn normalized_absolute(path: &Path) -> Result<PathBuf, RuntimeError> {
    let absolute = std::path::absolute(path).map_err(|error| RuntimeError::Storage {
        message: format!("resolving {}: {error}", path.display()),
    })?;
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            component => normalized.push(component.as_os_str()),
        }
    }
    Ok(normalized)
}

fn paths_overlap(left: &Path, right: &Path) -> bool {
    path_contains(left, right) || path_contains(right, left)
}

fn path_contains(parent: &Path, child: &Path) -> bool {
    let parent = comparable_path(parent);
    let child = comparable_path(child);
    let parent = parent.trim_end_matches('/');
    child == parent || child.starts_with(&format!("{parent}/"))
}

fn comparable_path(path: &Path) -> String {
    let path = path.to_string_lossy().replace('\\', "/");
    if cfg!(windows) {
        path.to_ascii_lowercase()
    } else {
        path
    }
}

fn env_bool(key: &str) -> Option<bool> {
    let value = non_empty_env(key)?;
    let text = value.to_string_lossy();
    match parse_bool(&text) {
        Some(value) => Some(value),
        None => {
            tracing::warn!(variable = key, value = %text, "ignoring invalid boolean environment variable");
            None
        }
    }
}

fn env_u64(key: &str) -> Option<u64> {
    let value = non_empty_env(key)?;
    let text = value.to_string_lossy();
    match text.trim().parse::<u64>() {
        Ok(value) => Some(value),
        Err(_) => {
            tracing::warn!(variable = key, value = %text, "ignoring invalid numeric environment variable");
            None
        }
    }
}

fn env_u32(key: &str) -> Option<u32> {
    let value = non_empty_env(key)?;
    let text = value.to_string_lossy();
    match text.trim().parse::<u32>() {
        Ok(value) => Some(value),
        Err(_) => {
            tracing::warn!(variable = key, value = %text, "ignoring invalid numeric environment variable");
            None
        }
    }
}

fn parse_bool(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// The download/registry hub.
pub struct Hub {
    config: HubConfig,
    store: Option<Arc<dyn ManifestStore>>,
}

impl Hub {
    /// A hub backed by the default filesystem store in `config.store_dir`.
    pub fn new(config: HubConfig) -> Self {
        Self {
            config,
            store: None,
        }
    }

    /// A hub backed by a caller-supplied store.
    pub fn with_store(config: HubConfig, store: Arc<dyn ManifestStore>) -> Self {
        Self {
            config,
            store: Some(store),
        }
    }

    /// The configured store, or the filesystem store at `store_dir`.
    pub fn store(&self) -> Arc<dyn ManifestStore> {
        self.store
            .clone()
            .unwrap_or_else(|| Arc::new(Store::open(self.config.store_dir.clone())))
    }

    pub fn config(&self) -> &HubConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut HubConfig {
        &mut self.config
    }

    pub fn model_dir(&self, name: &str) -> PathBuf {
        self.config.model_dir(name)
    }

    /// Materialize `reference` into `models_dir/<name>` and return its manifest.
    ///
    /// `hint` is the catalog entry when the reference is already known (for
    /// example `laya`); otherwise the repository must ship
    /// `olaya.manifest.json`.
    pub fn pull(
        &self,
        reference: &str,
        hint: Option<&RepoManifest>,
    ) -> Result<RepoManifest, RuntimeError> {
        if self.config.offline {
            return Err(RuntimeError::Registry {
                message: "offline mode is enabled".to_owned(),
            });
        }
        // A missing cache/staging directory is not an error: recreate it.
        self.config.ensure_dirs()?;
        let manifest = match hint {
            Some(manifest) => manifest.clone(),
            None => self.fetch_manifest(reference)?,
        };
        manifest.validate().map_err(|error| RuntimeError::Storage {
            message: error.to_string(),
        })?;
        self.validate_manifest_network(&manifest, reference, hint.is_none())?;

        let destination = self.config.model_dir(&manifest.name);
        std::fs::create_dir_all(&destination).map_err(storage)?;
        // Also repairs files downloaded by older shaul layouts.
        self.normalize_downloaded(&destination, &manifest)?;
        let store = self.store();
        let stored = store
            .get(&manifest.name)
            .ok()
            .filter(|stored| crate::store::matches_manifest(stored, &manifest));

        if self.files_present(&manifest, &destination) {
            if stored.is_none() {
                import_with_cleanup(store.as_ref(), &manifest, &destination)?;
            }
            tracing::info!(model = %manifest.name, "model is already present");
            return Ok(manifest);
        }

        if let Some(stored) = &stored {
            tracing::info!(model = %manifest.name, "materializing model from the store");
            match store.materialize(stored, &destination) {
                Ok(()) if self.files_present(&manifest, &destination) => return Ok(manifest),
                Ok(()) => tracing::warn!(
                    model = %manifest.name,
                    "store materialization is incomplete; downloading instead"
                ),
                Err(error) => tracing::warn!(
                    model = %manifest.name,
                    %error,
                    "store materialization failed; downloading instead"
                ),
            }
        }

        let source = manifest
            .source
            .clone()
            .unwrap_or_else(|| reference.to_owned());
        tracing::info!(
            model = %manifest.name,
            source = %redact_url(&source),
            "pulling model"
        );
        self.download(&source, &destination, &manifest)?;

        if !self.files_present(&manifest, &destination) {
            return Err(RuntimeError::Storage {
                message: format!(
                    "model {} is incomplete after pull in {}",
                    manifest.name,
                    destination.display()
                ),
            });
        }
        import_with_cleanup(store.as_ref(), &manifest, &destination)?;
        Ok(manifest)
    }

    /// Reject network targets that point at loopback/private/link-local
    /// addresses unless `allow_private_network` is set. `manifest_is_remote`
    /// also forbids a remote manifest from redirecting to a local filesystem
    /// path via `source`.
    pub(crate) fn validate_manifest_network(
        &self,
        manifest: &RepoManifest,
        reference: &str,
        manifest_is_remote: bool,
    ) -> Result<(), RuntimeError> {
        if self.config.allow_private_network {
            return Ok(());
        }
        let reference_is_local = local_path(reference).is_some();
        if let Some(source) = manifest.source.as_deref() {
            if source_is_local(source) {
                if manifest_is_remote && !reference_is_local {
                    return Err(RuntimeError::Registry {
                        message: format!(
                            "manifest source {} points to the local filesystem; set \
                             [hub].allow_private_network=true to allow this",
                            redact_url(source)
                        ),
                    });
                }
            } else if source.starts_with("http://") || source.starts_with("https://") {
                self.check_public_url(source, "manifest source")?;
            }
        }
        for file in &manifest.files {
            if let Some(url) = file.url.as_deref() {
                self.check_public_url(url, &format!("file {}", file.path))?;
            }
        }
        Ok(())
    }

    fn check_public_url(&self, raw: &str, context: &str) -> Result<(), RuntimeError> {
        if self.config.allow_private_network {
            return Ok(());
        }
        check_public_url(raw, context).map_err(|message| RuntimeError::Registry { message })
    }

    fn files_present(&self, manifest: &RepoManifest, dir: &Path) -> bool {
        let base = model_base(&manifest.subfolder, dir);
        manifest.files.iter().all(|file| {
            let path = base.join(&file.path);
            match (std::fs::metadata(&path), file.size) {
                (Ok(metadata), Some(size)) => metadata.is_file() && metadata.len() == size,
                (Ok(metadata), None) => metadata.is_file(),
                _ => false,
            }
        })
    }

    fn download(
        &self,
        source: &str,
        destination: &Path,
        manifest: &RepoManifest,
    ) -> Result<(), RuntimeError> {
        if let Some(path) = local_path(source) {
            self.copy_local(&path, destination, manifest)?;
            return self.download_urls(destination, manifest);
        }
        // Files with an absolute URL (derived layers hosted outside the model
        // repository) are fetched separately; shaul only sees repository files.
        let paths = manifest
            .files
            .iter()
            .filter(|file| file.url.is_none())
            .map(|file| match &manifest.subfolder {
                Some(subfolder) => format!("{subfolder}/{}", file.path),
                None => file.path.clone(),
            })
            .collect::<Vec<_>>();
        if !paths.is_empty() {
            let verify_provider = !manifest.files.iter().all(|file| file.sha256.is_some());
            self.download_paths(
                source,
                destination,
                &paths,
                manifest.revision.as_deref(),
                verify_provider,
            )?;
        }
        self.normalize_downloaded(destination, manifest)?;
        self.download_urls(destination, manifest)
    }

    /// Fetch manifest files that declare an absolute `url` (derived decision or
    /// calibration layers that the model repository does not ship).
    #[cfg(feature = "hub")]
    fn download_urls(
        &self,
        destination: &Path,
        manifest: &RepoManifest,
    ) -> Result<(), RuntimeError> {
        let base = model_base(&manifest.subfolder, destination);
        let missing = manifest
            .files
            .iter()
            .filter(|file| file.url.is_some() && !base.join(&file.path).is_file())
            .collect::<Vec<_>>();
        if missing.is_empty() {
            return Ok(());
        }

        let known_bytes = missing
            .iter()
            .filter_map(|file| file.size)
            .fold(0u64, u64::saturating_add);
        let has_unknown_size = missing.iter().any(|file| file.size.is_none());
        // reqwest's blocking client only exposes a total-request timeout, so
        // derive a generous bound from the declared sizes instead of stopping
        // a large download at a fixed 5 minutes.
        let mut timeout_secs = known_bytes / (256 * 1024) + self.config.download_timeout_secs;
        if has_unknown_size {
            timeout_secs = timeout_secs.saturating_add(3600);
        }
        let timeout_secs = timeout_secs.clamp(self.config.download_timeout_secs, 24 * 3600);

        let mut builder = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(self.config.connect_timeout_secs))
            .timeout(Duration::from_secs(timeout_secs));
        if let Some(proxy) = &self.config.proxy {
            if proxy.trim().is_empty() {
                // Explicitly bypass ambient HTTP(S)_PROXY variables.
                builder = builder.no_proxy();
            } else {
                let mut proxy =
                    reqwest::Proxy::all(proxy).map_err(|error| RuntimeError::Registry {
                        message: format!("invalid proxy {}: {error}", redact_url(proxy)),
                    })?;
                if let Some(no_proxy) = self
                    .config
                    .no_proxy
                    .as_deref()
                    .and_then(reqwest::NoProxy::from_string)
                {
                    proxy = proxy.no_proxy(Some(no_proxy));
                }
                builder = builder.proxy(proxy);
            }
        }
        if !self.config.allow_private_network {
            // A public URL may redirect to an internal address; validate each
            // hop before following it.
            builder = builder.redirect(reqwest::redirect::Policy::custom(|attempt| {
                if attempt.previous().len() >= 10 {
                    return attempt.error(std::io::Error::other("too many redirects"));
                }
                match check_public_url(attempt.url().as_str(), "redirect") {
                    Ok(()) => attempt.follow(),
                    Err(message) => attempt.error(std::io::Error::other(message)),
                }
            }));
        }
        let client = builder.build().map_err(|error| RuntimeError::Registry {
            message: format!("building the HTTP client: {error}"),
        })?;
        let interactive = std::io::stderr().is_terminal();
        let mut progress = TerminalProgress::new(interactive);

        for file in missing {
            let url = resolve_hf_url(
                self.config.hf_endpoint.as_deref(),
                file.url.as_deref().expect("filtered by url"),
            );
            let log_url = redact_url(&url);
            let target = base.join(&file.path);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(storage)?;
            }
            let temp = download_part_path(&target);
            let result = (|| -> Result<(), RuntimeError> {
                let mut response = client
                    .get(&url)
                    .send()
                    .and_then(reqwest::blocking::Response::error_for_status)
                    .map_err(|error| RuntimeError::Registry {
                        message: format!("downloading {log_url}: {}", error.without_url()),
                    })?;
                let total = response.content_length();
                if let (Some(expected), Some(total)) = (file.size, total)
                    && total > expected
                {
                    return Err(RuntimeError::Storage {
                        message: format!(
                            "{log_url} declares {expected} bytes but the server offers {total}"
                        ),
                    });
                }
                if interactive {
                    progress.update(&progress_line(&file.path, 0, total));
                } else {
                    tracing::info!(
                        file = %file.path,
                        total = %total.map(human_bytes).unwrap_or_else(|| "unknown".to_owned()),
                        "downloading file"
                    );
                }
                let mut output = std::fs::File::create(&temp).map_err(storage)?;
                let mut hasher = Sha256::new();
                let mut size = 0u64;
                let mut last_update = Instant::now();
                let interval = if interactive {
                    Duration::from_millis(100)
                } else {
                    Duration::from_secs(1)
                };
                let mut buffer = [0u8; 64 * 1024];
                loop {
                    let read =
                        response
                            .read(&mut buffer)
                            .map_err(|error| RuntimeError::Registry {
                                message: format!("reading {log_url}: {error}"),
                            })?;
                    if read == 0 {
                        break;
                    }
                    size += read as u64;
                    if let Some(expected) = file.size
                        && size > expected
                    {
                        return Err(RuntimeError::Storage {
                            message: format!(
                                "{log_url} is larger than the {expected} bytes declared by the manifest"
                            ),
                        });
                    }
                    hasher.update(&buffer[..read]);
                    output.write_all(&buffer[..read]).map_err(storage)?;
                    if last_update.elapsed() >= interval {
                        if interactive {
                            progress.update(&progress_line(&file.path, size, total));
                        } else {
                            tracing::info!(
                                file = %file.path,
                                downloaded = %human_bytes(size),
                                total = %total.map(human_bytes).unwrap_or_else(|| "unknown".to_owned()),
                                "download progress"
                            );
                        }
                        last_update = Instant::now();
                    }
                }
                output.sync_all().map_err(storage)?;
                drop(output);
                let digest = hex::encode(hasher.finalize());
                let invalid = file.size.is_some_and(|expected| expected != size)
                    || file
                        .sha256
                        .as_deref()
                        .is_some_and(|expected| !expected.eq_ignore_ascii_case(&digest));
                if invalid {
                    return Err(RuntimeError::Storage {
                        message: format!(
                            "{log_url} does not match the manifest (size {size}, sha256 {digest})"
                        ),
                    });
                }
                std::fs::rename(&temp, &target).map_err(storage)
            })();
            if let Err(error) = result {
                let _ = std::fs::remove_file(&temp);
                return Err(error);
            }
            let downloaded_size = std::fs::metadata(&target)
                .ok()
                .map(|metadata| metadata.len())
                .or(file.size)
                .unwrap_or(0);
            if interactive {
                progress.update(&progress_line(
                    &file.path,
                    downloaded_size,
                    file.size.or(Some(downloaded_size)),
                ));
            } else {
                tracing::info!(
                    file = %file.path,
                    size = %human_bytes(downloaded_size),
                    "downloaded file"
                );
            }
        }
        Ok(())
    }

    #[cfg(not(feature = "hub"))]
    fn download_urls(
        &self,
        _destination: &Path,
        _manifest: &RepoManifest,
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    /// shaul's Hub backend writes `<destination>/<repo-name>/<path>`; move the
    /// manifest's files to the layout the family expects.
    fn normalize_downloaded(
        &self,
        destination: &Path,
        manifest: &RepoManifest,
    ) -> Result<(), RuntimeError> {
        for file in &manifest.files {
            let relative = match &manifest.subfolder {
                Some(subfolder) => format!("{subfolder}/{}", file.path),
                None => file.path.clone(),
            };
            let target = destination.join(&relative);
            if target.is_file() {
                continue;
            }
            let Some(source) = find_downloaded(destination, &relative) else {
                continue;
            };
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(storage)?;
            }
            if target.exists() {
                std::fs::remove_file(&target).map_err(storage)?;
            }
            if std::fs::rename(&source, &target).is_err() {
                std::fs::copy(&source, &target).map_err(|error| RuntimeError::Storage {
                    message: format!(
                        "moving downloaded {} to {}: {error}",
                        source.display(),
                        target.display()
                    ),
                })?;
                let _ = std::fs::remove_file(&source);
            }
        }
        remove_empty_dirs(destination);
        Ok(())
    }

    fn copy_local(
        &self,
        source: &Path,
        destination: &Path,
        manifest: &RepoManifest,
    ) -> Result<(), RuntimeError> {
        let from_base = model_base(&manifest.subfolder, source);
        let to_base = model_base(&manifest.subfolder, destination);
        for file in &manifest.files {
            let from = from_base.join(&file.path);
            let to = to_base.join(&file.path);
            if from == to {
                continue;
            }
            if file.url.is_some() && !from.is_file() {
                // Fetched from its URL instead.
                continue;
            }
            if let Some(parent) = to.parent() {
                std::fs::create_dir_all(parent).map_err(storage)?;
            }
            std::fs::copy(&from, &to).map_err(|error| RuntimeError::Storage {
                message: format!("copying {} to {}: {error}", from.display(), to.display()),
            })?;
        }
        Ok(())
    }

    #[cfg(feature = "hub")]
    fn download_paths(
        &self,
        source: &str,
        destination: &Path,
        paths: &[String],
        revision: Option<&str>,
        verify_provider: bool,
    ) -> Result<(), RuntimeError> {
        // shaul 4.x stores engine-wide settings under `Config::core`; the
        // Hub-provider settings stay in `Config::hub`.
        let mut config = shaul::Config::default();
        config.core.state_dir = Some(self.config.cache_dir.join("state"));
        config.hub.hf_endpoint = self.config.hf_endpoint.clone();
        config.hub.modelscope_endpoint = self.config.modelscope_endpoint.clone();
        config.core.network.proxy = self.config.proxy.clone();
        config.core.network.no_proxy = self.config.no_proxy.clone();
        config.core.network.timeout_secs = self.config.download_timeout_secs;
        config.core.network.connect_timeout_secs = self.config.connect_timeout_secs;
        config.core.network.retries = self.config.download_retries;
        config.core.download.content_cache = false;
        config.core.download.resume = true;

        let engine = shaul::default_blocking_engine(config).map_err(registry)?;
        let link = shaul::Link::new(source).map_err(registry)?;
        // olaya verifies manifest-declared sha256 digests itself after the
        // download (or in Store::import when the manifest pins every file),
        // so the provider-level check is disabled here to keep a single
        // authoritative verification policy.
        let verify_after_download = verify_provider;
        if verify_after_download {
            tracing::debug!(
                endpoint = self.config.hf_endpoint.as_deref().unwrap_or("-"),
                "provider git-blob checksums are not enforced; \
                 sha256 checksums are verified after download"
            );
        }
        let options = shaul::TaskOptions {
            include: paths.to_vec(),
            overwrite: true,
            // Verification happens below (authoritative sha256) or in
            // Store::import (manifests that declare every file's sha256).
            verify: Some(shaul::VerifyMode::Disabled),
            revision: revision.map(str::to_owned),
            ..Default::default()
        };

        // A previous process may have crashed while the sidecar said
        // `Running`. shaul refuses to run such a task, so requeue tasks
        // whose cross-process run lock is free before adding ours.
        engine.requeue_stale().map_err(registry)?;

        let requested = options.clone();
        let mut task = engine
            .add(link.clone(), destination.to_path_buf(), options)
            .map_err(registry)?;
        if task.state == shaul::TaskState::Running {
            return Err(RuntimeError::Registry {
                message: format!(
                    "another olaya process is already downloading {} into {}; \
                     wait for it to finish and retry",
                    redact_url(source),
                    destination.display()
                ),
            });
        }
        // A pending/paused task may have captured an older manifest's file
        // list or revision. Resolve that instead of downloading stale paths.
        let options_changed = task.options.include != requested.include
            || task.options.exclude != requested.exclude
            || task.options.revision != requested.revision;
        if options_changed
            && (task.state == shaul::TaskState::Pending || task.state == shaul::TaskState::Paused)
        {
            if let Err(error) = engine.cancel(task.id) {
                tracing::warn!(%error, "could not cancel a stale download task");
            }
            let mut forced = requested.clone();
            forced.force = true;
            task = engine
                .add(link, destination.to_path_buf(), forced)
                .map_err(registry)?;
        }

        // shaul reports byte-level progress on a channel; forward it to the
        // log while the blocking download runs.
        let events = engine.subscribe();
        let stop = Arc::new(AtomicBool::new(false));
        let progress_stop = Arc::clone(&stop);
        let progress = std::thread::spawn(move || log_download_progress(events, progress_stop));

        let downloaded = engine.run_task(task.id).map_err(registry);
        stop.store(true, Ordering::Relaxed);
        let _ = progress.join();
        let task = downloaded?;
        if verify_after_download {
            verify_task_checksums(destination, &task)?;
        }

        tracing::info!(
            state = ?task.state,
            files = task.files.len(),
            bytes = task.files.iter().map(|file| file.downloaded).sum::<u64>(),
            "download finished"
        );
        Ok(())
    }

    #[cfg(not(feature = "hub"))]
    fn download_paths(
        &self,
        _source: &str,
        _destination: &Path,
        _paths: &[String],
        _revision: Option<&str>,
        _verify_provider: bool,
    ) -> Result<(), RuntimeError> {
        Err(RuntimeError::Unsupported {
            message: "hub support is not compiled in; enable the `hub` feature".to_owned(),
        })
    }

    /// Fetch and parse `olaya.manifest.json` from a repository without
    /// materializing any model files.
    ///
    /// The caller is responsible for validating the manifest before using it.
    pub fn fetch_manifest(&self, reference: &str) -> Result<RepoManifest, RuntimeError> {
        if local_path(reference).is_some() {
            let path = local_path(reference).expect("checked above");
            let manifest_path = path.join(olaya_core::REPO_MANIFEST_FILE);
            let bytes = read_manifest_bytes(&manifest_path, false)?;
            return serde_json::from_slice(&bytes).map_err(|error| RuntimeError::Storage {
                message: format!("parsing {}: {error}", manifest_path.display()),
            });
        }

        let staging = self
            .config
            .tmp_dir
            .join("manifests")
            .join(staging_reference(reference));
        std::fs::create_dir_all(&staging).map_err(storage)?;
        self.download_paths(
            reference,
            &staging,
            &[olaya_core::REPO_MANIFEST_FILE.to_owned()],
            None,
            true,
        )?;
        let manifest_path =
            find_downloaded(&staging, olaya_core::REPO_MANIFEST_FILE).ok_or_else(|| {
                RuntimeError::Registry {
                    message: format!(
                        "{} has no {}; publish one in the repository or add a catalog entry",
                        redact_url(reference),
                        olaya_core::REPO_MANIFEST_FILE
                    ),
                }
            })?;
        let bytes = read_manifest_bytes(&manifest_path, true)?;
        serde_json::from_slice(&bytes).map_err(|error| RuntimeError::Registry {
            message: format!("parsing {}: {error}", manifest_path.display()),
        })
    }
}

/// Re-verify the checksums shaul knows are authoritative (currently LFS
/// sha256) when its provider verification is bypassed.
#[cfg(feature = "hub")]
fn verify_task_checksums(destination: &Path, task: &shaul::Task) -> Result<(), RuntimeError> {
    for file in &task.files {
        if !file.selected {
            continue;
        }
        let Some(expected) = &file.checksum else {
            continue;
        };
        if expected.algorithm != shaul::ChecksumAlgorithm::Sha256 {
            continue;
        }
        let path =
            find_downloaded(destination, &file.path).ok_or_else(|| RuntimeError::Storage {
                message: format!("downloaded file {} is missing", file.path),
            })?;
        let actual = sha256_file(&path)?;
        if !actual.eq_ignore_ascii_case(&expected.hex) {
            return Err(RuntimeError::Registry {
                message: format!(
                    "checksum mismatch for {}: expected sha256:{}, got sha256:{actual}",
                    file.path, expected.hex
                ),
            });
        }
    }
    Ok(())
}

#[cfg(feature = "hub")]
fn sha256_file(path: &Path) -> Result<String, RuntimeError> {
    let mut file = std::fs::File::open(path).map_err(storage)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(storage)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(feature = "hub")]
fn log_download_progress(
    events: std::sync::mpsc::Receiver<shaul::DownloadEvent>,
    stop: Arc<AtomicBool>,
) {
    let interactive = std::io::stderr().is_terminal();
    let mut progress = TerminalProgress::new(interactive);
    let mut last_logged = HashMap::new();
    let mut last_render = None;
    loop {
        let event = match events.recv_timeout(Duration::from_millis(250)) {
            Ok(event) => event,
            Err(RecvTimeoutError::Timeout) => {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };

        match event.kind {
            shaul::EventKind::FileStarted {
                file, total_bytes, ..
            } => {
                if interactive {
                    progress.update(&progress_line(&file, 0, total_bytes));
                    last_render = Some(Instant::now());
                } else {
                    last_logged.insert(file.clone(), Instant::now());
                    tracing::info!(
                        file = %file,
                        total = %total_bytes.map(human_bytes).unwrap_or_else(|| "unknown".to_owned()),
                        "downloading file"
                    );
                }
            }
            shaul::EventKind::Progress {
                file,
                downloaded_bytes,
                total_bytes,
                ..
            } => {
                let now = Instant::now();
                if interactive {
                    let due = last_render.is_none_or(|previous| {
                        now.duration_since(previous) >= Duration::from_millis(100)
                    });
                    if due {
                        progress.update(&progress_line(&file, downloaded_bytes, total_bytes));
                        last_render = Some(now);
                    }
                } else {
                    let due = last_logged.get(&file).is_none_or(|previous| {
                        now.duration_since(*previous) >= Duration::from_secs(1)
                    });
                    if due {
                        last_logged.insert(file.clone(), now);
                        tracing::info!(
                            file = %file,
                            downloaded = %human_bytes(downloaded_bytes),
                            total = %total_bytes.map(human_bytes).unwrap_or_else(|| "unknown".to_owned()),
                            "download progress"
                        );
                    }
                }
            }
            shaul::EventKind::FileCompleted { file, size, .. } => {
                if interactive {
                    progress.update(&progress_line(&file, size, Some(size)));
                } else {
                    last_logged.remove(&file);
                    tracing::info!(file = %file, size = %human_bytes(size), "downloaded file");
                }
            }
            shaul::EventKind::Warning { message, .. } => {
                if interactive {
                    progress.clear();
                }
                tracing::warn!(%message, "download warning");
            }
            _ => {}
        }
    }
    progress.clear();
}

#[cfg(feature = "hub")]
struct TerminalProgress {
    active: bool,
    last_len: usize,
}

#[cfg(feature = "hub")]
impl TerminalProgress {
    fn new(active: bool) -> Self {
        Self {
            active,
            last_len: 0,
        }
    }

    fn update(&mut self, line: &str) {
        if !self.active {
            return;
        }
        let width = line.chars().count();
        let padding = self.last_len.saturating_sub(width);
        let mut stderr = std::io::stderr().lock();
        let _ = write!(stderr, "\r{line}{}", " ".repeat(padding));
        let _ = stderr.flush();
        self.last_len = width;
    }

    fn clear(&mut self) {
        if !self.active || self.last_len == 0 {
            return;
        }
        let mut stderr = std::io::stderr().lock();
        let _ = write!(stderr, "\r{}\r", " ".repeat(self.last_len));
        let _ = stderr.flush();
        self.last_len = 0;
    }
}

#[cfg(feature = "hub")]
impl Drop for TerminalProgress {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(feature = "hub")]
fn progress_line(file: &str, downloaded: u64, total: Option<u64>) -> String {
    let name = if file.chars().count() > 48 {
        let mut name = file.chars().take(45).collect::<String>();
        name.push_str("...");
        name
    } else {
        file.to_owned()
    };
    match total.filter(|total| *total > 0) {
        Some(total) => {
            let percent = downloaded.min(total).saturating_mul(100) / total;
            let filled = (percent as usize * 20 / 100).min(20);
            format!(
                "pulling {name} [{}{}] {percent:>3}% {}/{}",
                "#".repeat(filled),
                "-".repeat(20 - filled),
                human_bytes(downloaded),
                human_bytes(total)
            )
        }
        None => format!("pulling {name} {}", human_bytes(downloaded)),
    }
}

#[cfg(feature = "hub")]
fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(feature = "hub")]
fn resolve_hf_url(endpoint: Option<&str>, url: &str) -> String {
    let Some(endpoint) = endpoint else {
        return url.to_owned();
    };
    const PREFIXES: [&str; 4] = [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://www.huggingface.co/",
        "http://www.huggingface.co/",
    ];
    for prefix in PREFIXES {
        if let Some(path) = url.strip_prefix(prefix) {
            return format!("{}/{}", endpoint.trim_end_matches('/'), path);
        }
    }
    url.to_owned()
}

fn import_manifest(
    store: &dyn ManifestStore,
    manifest: &RepoManifest,
    destination: &Path,
) -> Result<(), StoreError> {
    store.put(manifest, destination).map(|_| ())
}

/// Import a model, removing a corrupt source file so that the next pull
/// downloads it again instead of failing on the same bytes forever.
fn import_with_cleanup(
    store: &dyn ManifestStore,
    manifest: &RepoManifest,
    destination: &Path,
) -> Result<(), RuntimeError> {
    import_manifest(store, manifest, destination).map_err(|error| {
        if let StoreError::DigestMismatch { path, .. } | StoreError::SizeMismatch { path, .. } =
            &error
            && path.starts_with(destination)
        {
            let _ = std::fs::remove_file(path);
        }
        RuntimeError::Storage {
            message: format!("storing {}: {error}", manifest.name),
        }
    })
}

/// Find a downloaded file by its repository-relative path. shaul may add a
/// `<repo-name>/` prefix, so accept any suffix match.
fn find_downloaded(root: &Path, relative: &str) -> Option<PathBuf> {
    let relative = relative.replace('\\', "/");
    let direct = root.join(relative.replace('/', std::path::MAIN_SEPARATOR_STR));
    if direct.is_file() {
        return Some(direct);
    }
    let mut matches = Vec::new();
    collect_downloaded(root, root, &relative, &mut matches);
    matches.sort_by_key(|path| path.components().count());
    matches.into_iter().next()
}

fn collect_downloaded(root: &Path, dir: &Path, relative: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        // Do not follow symlinks: a link planted in the model directory must
        // not let normalization move unrelated files from outside the tree.
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            collect_downloaded(root, &path, relative, out);
        } else if file_type.is_file() {
            let Ok(stripped) = path.strip_prefix(root) else {
                continue;
            };
            let stripped = stripped.to_string_lossy().replace('\\', "/");
            if matches_downloaded(&stripped, relative) {
                out.push(path);
            }
        }
    }
}

/// The expected file, either at the root or under one `<repo-name>/` prefix.
fn matches_downloaded(stripped: &str, relative: &str) -> bool {
    if stripped == relative {
        return true;
    }
    stripped
        .strip_suffix(&format!("/{relative}"))
        .is_some_and(|prefix| !prefix.contains('/'))
}

fn remove_empty_dirs(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            remove_empty_dirs(&path);
            let _ = std::fs::remove_dir(&path);
        }
    }
}

fn model_base(subfolder: &Option<String>, dir: &Path) -> PathBuf {
    match subfolder {
        Some(subfolder) => dir.join(subfolder),
        None => dir.to_path_buf(),
    }
}

fn local_path(reference: &str) -> Option<PathBuf> {
    if let Some(rest) = reference.strip_prefix("local:") {
        return Some(PathBuf::from(rest));
    }
    if let Some(rest) = reference.strip_prefix("file://") {
        return Some(PathBuf::from(rest));
    }
    let path = PathBuf::from(reference);
    path.exists().then_some(path)
}

fn check_public_url(raw: &str, context: &str) -> Result<(), String> {
    let url = url::Url::parse(raw).map_err(|error| format!("invalid URL in {context}: {error}"))?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(format!("{context} uses a non-HTTP URL"));
    }
    let host = url
        .host_str()
        .ok_or_else(|| format!("{context} URL has no host"))?;
    let bare = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(host);
    if let Ok(address) = bare.parse::<std::net::IpAddr>() {
        if !is_public_ip(address) {
            return Err(format!(
                "refusing to download from private or loopback address {bare} ({context}); \
                 set [hub].allow_private_network=true to allow"
            ));
        }
        return Ok(());
    }
    let lowercase = bare.to_ascii_lowercase();
    if lowercase == "localhost"
        || lowercase.ends_with(".localhost")
        || lowercase.ends_with(".local")
    {
        return Err(format!(
            "refusing to download from local host {bare} ({context}); set \
             [hub].allow_private_network=true to allow"
        ));
    }
    let port = url.port_or_known_default().unwrap_or(0);
    let addresses = (bare, port)
        .to_socket_addrs()
        .map_err(|error| format!("resolving {bare} for {context}: {error}"))?;
    let mut any = false;
    for address in addresses {
        any = true;
        if !is_public_ip(address.ip()) {
            return Err(format!(
                "{bare} resolves to a private or loopback address ({context}); set \
                 [hub].allow_private_network=true to allow"
            ));
        }
    }
    if !any {
        return Err(format!("{bare} did not resolve for {context}"));
    }
    Ok(())
}

fn source_is_local(source: &str) -> bool {
    if source.starts_with("local:") || source.starts_with("file://") {
        return true;
    }
    let path = Path::new(source);
    path.is_absolute() || path.exists()
}

/// Whether an address is globally routable enough to be a model source. The
/// goal is to block SSRF into loopback, private, link-local, CGNAT, and
/// metadata-style networks; it is intentionally conservative.
fn is_public_ip(address: std::net::IpAddr) -> bool {
    use std::net::IpAddr;
    match address {
        IpAddr::V4(address) => {
            let octets = address.octets();
            if address.is_private()
                || address.is_loopback()
                || address.is_link_local()
                || address.is_broadcast()
                || address.is_documentation()
                || address.is_multicast()
                || address.is_unspecified()
            {
                return false;
            }
            // 0.0.0.0/8, CGNAT 100.64/10, 192.0.0.0/24, 198.18/15, 240/4.
            if octets[0] == 0
                || (octets[0] == 100 && (64..=127).contains(&octets[1]))
                || (octets[0] == 192 && octets[1] == 0 && octets[2] == 0)
                || (octets[0] == 198 && matches!(octets[1], 18 | 19))
                || octets[0] >= 240
            {
                return false;
            }
            true
        }
        IpAddr::V6(address) => {
            if let Some(mapped) = address.to_ipv4_mapped() {
                return is_public_ip(IpAddr::V4(mapped));
            }
            let segments = address.segments();
            !address.is_loopback()
                && !address.is_unspecified()
                && !address.is_multicast()
                && (segments[0] & 0xfe00) != 0xfc00 // unique-local fc00::/7
                && (segments[0] & 0xffc0) != 0xfe80 // link-local fe80::/10
                && !(segments[0] == 0x2001 && segments[1] == 0x0db8) // documentation
        }
    }
}

fn sanitize_reference(reference: &str) -> String {
    reference
        .chars()
        .take(64)
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// A collision-resistant staging directory name for a manifest reference.
fn staging_reference(reference: &str) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    reference.hash(&mut hasher);
    format!("{}-{:016x}", sanitize_reference(reference), hasher.finish())
}

/// Drop credentials and the query/fragment from a URL before it is logged or
/// returned in an error. Signed download URLs often carry a token in the query.
pub fn redact_url(value: &str) -> String {
    if let Some((scheme, rest)) = value.split_once("://") {
        let authority_end = rest.find('/').unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        let path = redact_query(&rest[authority_end..]);
        if let Some(at) = authority.rfind('@') {
            return format!("{scheme}://redacted@{}", &authority[at + 1..]) + &path;
        }
        return format!("{scheme}://{authority}{path}");
    }
    redact_query(value)
}

fn redact_query(value: &str) -> String {
    let end = value.find(['?', '#']).unwrap_or(value.len());
    value[..end].to_owned()
}

/// A unique sibling file for an in-progress direct-URL download. Using
/// `with_extension("part")` could collide with a manifest file that already
/// has that name (and would truncate the final file).
#[cfg(feature = "hub")]
fn download_part_path(target: &Path) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let name = target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "download".to_owned());
    target.with_file_name(format!(
        ".{name}.olaya-part-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ))
}

/// Read a repository manifest with a size cap. `registry` selects the error
/// used for filesystem failures (`Storage` for local paths, `Registry` for
/// downloaded staging).
fn read_manifest_bytes(path: &Path, registry: bool) -> Result<Vec<u8>, RuntimeError> {
    let error = |message: String| {
        if registry {
            RuntimeError::Registry { message }
        } else {
            RuntimeError::Storage { message }
        }
    };
    let metadata = std::fs::metadata(path)
        .map_err(|source| error(format!("reading {}: {source}", path.display())))?;
    if metadata.len() > MAX_REPO_MANIFEST_BYTES {
        return Err(error(format!(
            "manifest {} is larger than the {MAX_REPO_MANIFEST_BYTES}-byte limit",
            path.display()
        )));
    }
    std::fs::read(path).map_err(|source| error(format!("reading {}: {source}", path.display())))
}

fn storage(error: std::io::Error) -> RuntimeError {
    RuntimeError::Storage {
        message: error.to_string(),
    }
}

#[cfg(feature = "hub")]
fn registry(error: shaul::Error) -> RuntimeError {
    RuntimeError::Registry {
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use olaya_core::{CalibrationMode, Capabilities, FileRole, ManifestFile};
    use tempfile::tempdir;

    fn manifest(subfolder: Option<&str>, files: &[(&str, u64)]) -> RepoManifest {
        RepoManifest {
            schema_version: 1,
            name: "tiny".to_owned(),
            aliases: Vec::new(),
            family: "tiny".to_owned(),
            engine: "candle".to_owned(),
            arch: "custom".to_owned(),
            format: "safetensors".to_owned(),
            layout: "tiny-v1".to_owned(),
            subfolder: subfolder.map(str::to_owned),
            files: files
                .iter()
                .map(|(path, size)| ManifestFile {
                    path: (*path).to_owned(),
                    role: FileRole::Other,
                    sha256: None,
                    size: Some(*size),
                    url: None,
                })
                .collect(),
            calibration_mode: CalibrationMode::Raw,
            capabilities: Capabilities::classification(),
            router: None,
            license: "Apache-2.0".to_owned(),
            description: "tiny".to_owned(),
            release_date: None,
            source: None,
            revision: None,
        }
    }

    fn hub() -> Hub {
        Hub::new(HubConfig::default())
    }

    #[test]
    fn rejects_disposable_directories_overlapping_models_or_store() {
        let mut config = HubConfig::default();
        config.models_dir = PathBuf::from("data/models");
        config.cache_dir = config.models_dir.join("cache");
        assert!(config.validate_layout().is_err());

        config.models_dir = PathBuf::from("data/models");
        config.cache_dir = PathBuf::from("data/cache");
        config.store_dir = PathBuf::from("data/cache/store");
        assert!(config.validate_layout().is_err());
    }

    #[test]
    fn boolean_environment_values_accept_common_spellings() {
        assert_eq!(parse_bool("true"), Some(true));
        assert_eq!(parse_bool("YES"), Some(true));
        assert_eq!(parse_bool("0"), Some(false));
        assert_eq!(parse_bool(" off "), Some(false));
        assert_eq!(parse_bool("maybe"), None);
    }

    #[test]
    fn hugging_face_uses_the_mirror_by_default() {
        assert_eq!(
            HubConfig::default().hf_endpoint.as_deref(),
            Some(DEFAULT_HF_ENDPOINT)
        );
    }

    #[test]
    fn progress_line_shows_a_bar_and_percent() {
        let line = progress_line("model.safetensors", 512, Some(1024));
        assert!(line.contains("pulling model.safetensors"));
        assert!(line.contains("50%"));
        assert!(line.contains("512 B/1.0 KiB"));
    }

    #[test]
    fn hugging_face_urls_are_rewritten_to_the_configured_endpoint() {
        assert_eq!(
            resolve_hf_url(
                Some("https://hf-mirror.com/"),
                "https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/resolve/abc/config.json"
            ),
            "https://hf-mirror.com/Qwen/Qwen3.5-0.8B-Base/resolve/abc/config.json"
        );
        assert_eq!(
            resolve_hf_url(
                Some("https://huggingface.co"),
                "https://www.huggingface.co/Qwen/model.bin?download=1"
            ),
            "https://huggingface.co/Qwen/model.bin?download=1"
        );
        assert_eq!(
            resolve_hf_url(Some("https://hf-mirror.com"), "https://ollaya.dev/blobs/x"),
            "https://ollaya.dev/blobs/x"
        );
        assert_eq!(
            resolve_hf_url(None, "https://huggingface.co/Qwen/model.bin"),
            "https://huggingface.co/Qwen/model.bin"
        );
    }

    #[test]
    fn normalizes_repo_prefixed_downloads() {
        let root = tempdir().expect("tempdir");
        let repo = root.path().join("Repo-Name");
        std::fs::create_dir_all(repo.join("tokenizer")).expect("tokenizer dir");
        std::fs::write(repo.join("model.safetensors"), b"weights").expect("weight");
        std::fs::write(repo.join("tokenizer/tokenizer.json"), b"{}").expect("tokenizer");

        let manifest = manifest(
            None,
            &[("model.safetensors", 7), ("tokenizer/tokenizer.json", 2)],
        );
        hub()
            .normalize_downloaded(root.path(), &manifest)
            .expect("normalize");

        assert_eq!(
            std::fs::read(root.path().join("model.safetensors")).expect("weight"),
            b"weights"
        );
        assert!(root.path().join("tokenizer/tokenizer.json").is_file());
        assert!(!repo.exists(), "empty repo prefix should be removed");
    }

    #[test]
    fn normalizes_a_subfolder_download() {
        let root = tempdir().expect("tempdir");
        let repo = root.path().join("Repo-Name");
        std::fs::create_dir_all(repo.join("multilingual")).expect("subfolder");
        std::fs::write(repo.join("multilingual/model.safetensors"), b"multi").expect("weight");

        let manifest = manifest(Some("multilingual"), &[("model.safetensors", 5)]);
        hub()
            .normalize_downloaded(root.path(), &manifest)
            .expect("normalize");

        assert_eq!(
            std::fs::read(root.path().join("multilingual/model.safetensors")).expect("weight"),
            b"multi"
        );
        assert!(!repo.exists(), "empty repo prefix should be removed");
    }

    #[test]
    fn matches_only_one_repo_prefix() {
        assert!(matches_downloaded("config.json", "config.json"));
        assert!(matches_downloaded("Repo/config.json", "config.json"));
        assert!(!matches_downloaded(
            "Repo/encoder/config.json",
            "config.json"
        ));
        assert!(matches_downloaded(
            "Repo/encoder/config.json",
            "encoder/config.json"
        ));
    }

    #[test]
    fn finds_a_nested_repository_manifest() {
        let root = tempdir().expect("tempdir");
        let repo = root.path().join("Repo");
        std::fs::create_dir_all(&repo).expect("repo dir");
        std::fs::write(repo.join(olaya_core::REPO_MANIFEST_FILE), b"{}").expect("manifest");

        let found = find_downloaded(root.path(), olaya_core::REPO_MANIFEST_FILE).expect("found");
        assert_eq!(found, repo.join(olaya_core::REPO_MANIFEST_FILE));
    }

    #[test]
    fn redacts_credentials_and_query_tokens() {
        assert_eq!(
            redact_url("https://user:pass@example.com/model.bin?token=secret#frag"),
            "https://redacted@example.com/model.bin"
        );
        assert_eq!(
            redact_url("http://127.0.0.1:8080/download?token=secret"),
            "http://127.0.0.1:8080/download"
        );
        assert_eq!(redact_url("hf://org/repo"), "hf://org/repo");
        assert_eq!(redact_url("local:C:\\models"), "local:C:\\models");
    }

    #[test]
    fn rejects_a_manifest_name_that_escapes_the_model_root() {
        let root = tempdir().expect("tempdir");
        let config = HubConfig {
            models_dir: root.path().join("models"),
            cache_dir: root.path().join("cache"),
            tmp_dir: root.path().join("tmp"),
            store_dir: root.path().join("store"),
            ..HubConfig::default()
        };
        let hub = Hub::new(config);
        let mut manifest = manifest(None, &[("model.safetensors", 7)]);
        manifest.name = "../escape".to_owned();
        let error = hub
            .pull("https://example.invalid/evil", Some(&manifest))
            .expect_err("traversal name is rejected");
        assert!(error.to_string().contains("invalid model name"), "{error}");
        assert!(!root.path().join("escape").exists());
    }

    #[cfg(feature = "hub")]
    #[test]
    fn direct_download_temp_files_never_collide_with_the_target() {
        let target = Path::new("repo").join("model.part");
        let first = download_part_path(&target);
        let second = download_part_path(&target);
        assert_ne!(first, target);
        assert_ne!(first, second);
        assert!(
            first
                .file_name()
                .is_some_and(|name| name.to_string_lossy().contains("olaya-part"))
        );
    }

    #[test]
    fn private_and_loopback_urls_are_rejected_by_default() {
        let hub = hub();
        for url in [
            "http://127.0.0.1/model.bin",
            "http://10.0.0.1/model.bin",
            "http://169.254.169.254/latest/meta-data",
            "http://[::1]/model.bin",
            "http://localhost/model.bin",
        ] {
            assert!(
                hub.check_public_url(url, "test").is_err(),
                "private URL was accepted: {url}"
            );
        }
        hub.check_public_url("http://8.8.8.8/model.bin", "test")
            .expect("public IP URL");

        let config = HubConfig {
            allow_private_network: true,
            ..HubConfig::default()
        };
        Hub::new(config)
            .check_public_url("http://127.0.0.1/model.bin", "test")
            .expect("explicit opt-in");
    }

    #[test]
    fn remote_manifests_cannot_use_a_local_source_by_default() {
        let root = tempdir().expect("tempdir");
        let config = HubConfig {
            models_dir: root.path().join("models"),
            cache_dir: root.path().join("cache"),
            tmp_dir: root.path().join("tmp"),
            store_dir: root.path().join("store"),
            ..HubConfig::default()
        };
        let hub = Hub::new(config);
        let mut manifest = manifest(None, &[("model.safetensors", 7)]);
        manifest.source = Some("local:C:\\models\\source".to_owned());
        let error = hub
            .validate_manifest_network(&manifest, "https://example.invalid/evil", true)
            .expect_err("local source is rejected");
        assert!(error.to_string().contains("local filesystem"), "{error}");

        let local_reference = format!("local:{}", root.path().display());
        hub.validate_manifest_network(&manifest, &local_reference, true)
            .expect("explicit local references may use local sources");
    }

    #[test]
    fn zero_network_timeouts_are_rejected() {
        let config = HubConfig {
            download_timeout_secs: 0,
            ..HubConfig::default()
        };
        assert!(config.validate_layout().is_err());
        let config = HubConfig {
            connect_timeout_secs: 0,
            ..HubConfig::default()
        };
        assert!(config.validate_layout().is_err());
    }
}

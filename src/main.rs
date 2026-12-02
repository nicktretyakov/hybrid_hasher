use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use blake3::Hasher as Blake3Hasher;
use clap::{Args, Parser};
use fnv::FnvHasher;
use globset::{Glob, GlobSet, GlobSetBuilder};
use hmac::{Hmac, Mac};
use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};
use ocl::{Buffer, ProQue};
use rand::{rngs::OsRng, RngCore};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::env;
use std::hash::Hasher;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::fs::{self, File};
use tokio::io::{AsyncReadExt, BufReader};
use tokio::sync::{mpsc, Semaphore};
use twox_hash::XxHash64;
use walkdir::WalkDir;
use zeroize::Zeroizing;

type HmacSha256 = Hmac<Sha256>;

/// Размер одного буфера: 1 МБ
const CHUNK_SIZE: usize = 1024 * 1024;

/// Группа взаимоисключающих источников секретного ключа HMAC
#[derive(Args, Debug)]
#[group(required = false, multiple = false)]
struct SecretKeySource {
    /// Передать ключ напрямую строкой (не рекомендуется для продакшена: виден в ps aux)
    #[arg(short, long)]
    key: Option<String>,

    /// Прочитать ключ из указанной переменной окружения (например: --key-env CI_HMAC_SECRET)
    #[arg(long = "key-env", value_name = "VAR_NAME")]
    key_env: Option<String>,

    /// Прочитать ключ из защищённого файла (например: --key-file /run/secrets/hmac_key)
    #[arg(long = "key-file", value_name = "FILE_PATH")]
    key_file: Option<PathBuf>,
}

/// Аргументы командной строки CLI-утилиты
#[derive(Parser, Debug)]
#[command(
    name = "hybrid_hasher",
    version = "0.8.0",
    about = "Высокоскоростной многопоточный и GPU-ускоренный CLI-хешер с генерацией ключей CSPRNG"
)]
struct CliArgs {
    /// Путь к файлу или директории для рекурсивного сканирования
    #[arg(short, long, default_value = ".")]
    path: PathBuf,

    /// Источник секретного ключа HMAC (--key, --key-env или --key-file)
    #[command(flatten)]
    secret_source: SecretKeySource,

    /// Сгенерировать криптостойкий 256-битный ключ (CSPRNG ОС) в указанный файл с правами 0600
    #[arg(long = "gen-key", value_name = "OUTPUT_KEY_PATH", conflicts_with_all = ["verify", "output"])]
    gen_key: Option<PathBuf>,

    /// Перезаписать существующий файл ключа при использовании --gen-key
    #[arg(long, default_value_t = false)]
    force: bool,

    /// Максимальное количество одновременно обрабатываемых файлов
    #[arg(short, long, default_value_t = 3)]
    concurrency: usize,

    /// Путь к OpenCL-ядру (.cl)
    #[arg(long, default_value = "sha256.cl")]
    kernel: PathBuf,

    /// Путь для сохранения отчёта (поддерживаются .json и .csv; рядом создаётся .sig)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Режим верификации: путь к эталонному JSON-отчёту для проверки целостности файлов
    #[arg(short, long, conflicts_with = "output")]
    verify: Option<PathBuf>,

    /// Пропустить проверку подписи .sig самого JSON-отчёта в режиме верификации
    #[arg(long, default_value_t = false)]
    no_sig: bool,

    /// Маски включаемых файлов (например: -i "*.tar.gz" -i "*.bin")
    #[arg(short = 'i', long = "include")]
    include: Vec<String>,

    /// Маски исключаемых файлов (например: -e "*.tmp" -e "target/**")
    #[arg(short = 'e', long = "exclude")]
    exclude: Vec<String>,

    /// Тихий режим: отключает прогресс-бары и лишний вывод для чистых логов CI/CD
    #[arg(short, long, default_value_t = false)]
    quiet: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct StreamHashReport {
    filename: String,
    total_bytes: u64,
    elapsed_ms: u128,
    speed_mbs: f64,
    sha256_hex: String,
    sha256_base64: String,
    hmac_sha256_hex: String,
    hmac_sha256_base64: String,
    blake3_hex: String,
    blake3_base64: String,
    fnv1a_u64: u64,
    fnv1a_hex: String,
    xxhash64_u64: u64,
    xxhash64_hex: String,
    gpu_status: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct AuditSummaryReport {
    total_files: usize,
    total_bytes: u64,
    total_elapsed_ms: u128,
    average_speed_mbs: f64,
    files: Vec<StreamHashReport>,
}

struct ChunkPayload {
    buffer: Vec<u8>,
    valid_bytes: usize,
}

struct GpuStreamHasher {
    pro_que: ProQue,
    buffer_input: Buffer<u8>,
    buffer_output: Buffer<u32>,
    running_checksum: u32,
}

impl GpuStreamHasher {
    fn new(kernel_src: &str, max_chunk_size: usize) -> Result<Self, ocl::Error> {
        let pro_que = ProQue::builder()
            .src(kernel_src)
            .dims(max_chunk_size)
            .build()?;

        let buffer_input = Buffer::<u8>::builder()
            .queue(pro_que.queue().clone())
            .flags(ocl::flags::MEM_READ_ONLY)
            .len(max_chunk_size)
            .build()?;

        let buffer_output = Buffer::<u32>::builder()
            .queue(pro_que.queue().clone())
            .flags(ocl::flags::MEM_WRITE_ONLY)
            .len(max_chunk_size)
            .build()?;

        Ok(Self {
            pro_que,
            buffer_input,
            buffer_output,
            running_checksum: 0,
        })
    }

    fn update(&mut self, chunk: &[u8]) -> Result<(), ocl::Error> {
        if chunk.is_empty() {
            return Ok(());
        }

        let len = chunk.len();
        self.buffer_input.write(chunk).enq()?;

        let kernel = self
            .pro_que
            .kernel_builder("sha256_transform")
            .global_work_size(len)
            .arg(&self.buffer_input)
            .arg(&self.buffer_output)
            .arg(len as u32)
            .build()?;

        unsafe {
            kernel.enq()?;
        }

        let mut out_chunk = vec![0u32; len];
        self.buffer_output.read(&mut out_chunk).enq()?;

        for val in out_chunk {
            self.running_checksum ^= val;
        }

        Ok(())
    }

    fn finalize(self) -> u32 {
        self.running_checksum
    }
}

/// Генерация 256-битного (32-байтного) криптостойкого ключа через CSPRNG ОС (OsRng)
/// и запись его на диск с правами 0600 в момент создания дескриптора
fn generate_csprng_key_file(
    target_path: &Path,
    force: bool,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if target_path.exists() && !force {
        return Err(format!(
            "Файл ключа '{}' уже существует. Используйте флаг --force для перезаписи.",
            target_path.display()
        )
        .into());
    }

    let mut raw_key = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *raw_key);

    let hex_key = Zeroizing::new(hex::encode(&*raw_key));

    let mut options = std::fs::OpenOptions::new();
    options.write(true);
    if force {
        options.create(true).truncate(true);
    } else {
        options.create_new(true);
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }

    let mut file = options.open(target_path).map_err(|e| {
        format!(
            "Не удалось создать файл ключа '{}': {}",
            target_path.display(),
            e
        )
    })?;

    file.write_all(hex_key.as_bytes())?;
    file.write_all(b"\n")?;
    file.sync_all()?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o600);
        std::fs::set_permissions(target_path, perms)?;
    }

    Ok(())
}

/// Безопасная загрузка секретного ключа с обёрткой Zeroizing
async fn load_secret_key(
    source: &SecretKeySource,
    quiet: bool,
) -> Result<Zeroizing<Vec<u8>>, Box<dyn std::error::Error + Send + Sync>> {
    if let Some(ref key_file_path) = source.key_file {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = fs::metadata(key_file_path).await {
                let mode = meta.permissions().mode();
                if mode & 0o077 != 0 && !quiet {
                    eprintln!(
                        "[ПРЕДУПРЕЖДЕНИЕ БЕЗОПАСНОСТИ] Файл ключа '{}' доступен другим пользователям (права {:o}). Рекомендуется: chmod 600 {}",
                        key_file_path.display(),
                        mode & 0o777,
                        key_file_path.display()
                    );
                }
            }
        }

        let raw_bytes = Zeroizing::new(fs::read(key_file_path).await.map_err(|e| {
            format!(
                "Не удалось прочитать файл секретного ключа '{}': {}",
                key_file_path.display(),
                e
            )
        })?);

        let trimmed = match String::from_utf8(raw_bytes.to_vec()) {
            Ok(s) => s.trim_end_matches(&['\r', '\n'][..]).as_bytes().to_vec(),
            Err(e) => e.into_bytes(),
        };

        if trimmed.is_empty() {
            return Err("Файл секретного ключа пуст".into());
        }

        return Ok(Zeroizing::new(trimmed));
    }

    if let Some(ref env_var_name) = source.key_env {
        let val = env::var(env_var_name).map_err(|_| {
            format!(
                "Переменная окружения '{}' с секретным ключом не найдена или не задана",
                env_var_name
            )
        })?;

        if val.is_empty() {
            return Err(format!("Переменная окружения '{}' пуста", env_var_name).into());
        }

        return Ok(Zeroizing::new(val.into_bytes()));
    }

    if let Some(ref direct_key) = source.key {
        if direct_key.is_empty() {
            return Err("Переданный через --key секретный ключ пуст".into());
        }
        return Ok(Zeroizing::new(direct_key.clone().into_bytes()));
    }

    if let Ok(default_env) = env::var("HYBRID_HASHER_KEY") {
        if !default_env.is_empty() {
            return Ok(Zeroizing::new(default_env.into_bytes()));
        }
    }

    if !quiet {
        eprintln!(
            "[ВНИМАНИЕ] Секретный ключ не задан (--key-file / --key-env). Используется встроенный тестовый ключ."
        );
    }

    Ok(Zeroizing::new(b"super_secret_hmac_key_2026".to_vec()))
}

fn build_signature_path(report_path: &Path) -> PathBuf {
    let mut sig_os_str = report_path.as_os_str().to_os_string();
    sig_os_str.push(".sig");
    PathBuf::from(sig_os_str)
}

fn sign_bytes_hmac(data: &[u8], secret_key: &[u8]) -> String {
    let mut mac = HmacSha256::new_from_slice(secret_key)
        .expect("HMAC принимает ключ любой длины");
    mac.update(data);
    hex::encode(mac.finalize().into_bytes())
}

fn verify_bytes_hmac(data: &[u8], secret_key: &[u8], expected_hex_sig: &str) -> bool {
    let Ok(expected_bytes) = hex::decode(expected_hex_sig.trim()) else {
        return false;
    };
    let mut mac = HmacSha256::new_from_slice(secret_key)
        .expect("HMAC принимает ключ любой длины");
    mac.update(data);
    mac.verify_slice(&expected_bytes).is_ok()
}

fn build_filter_sets(
    include_patterns: &[String],
    exclude_patterns: &[String],
) -> Result<(Option<GlobSet>, Option<GlobSet>), globset::Error> {
    let mut inc_builder = GlobSetBuilder::new();
    let mut exc_builder = GlobSetBuilder::new();
    let mut has_includes = false;
    let mut has_excludes = false;

    for raw_pat in include_patterns {
        if let Some(negated) = raw_pat.strip_prefix('!') {
            exc_builder.add(Glob::new(negated)?);
            has_excludes = true;
        } else {
            inc_builder.add(Glob::new(raw_pat)?);
            has_includes = true;
        }
    }

    for raw_pat in exclude_patterns {
        if let Some(negated) = raw_pat.strip_prefix('!') {
            inc_builder.add(Glob::new(negated)?);
            has_includes = true;
        } else {
            exc_builder.add(Glob::new(raw_pat)?);
            has_excludes = true;
        }
    }

    let inc_set = if has_includes {
        Some(inc_builder.build()?)
    } else {
        None
    };

    let exc_set = if has_excludes {
        Some(exc_builder.build()?)
    } else {
        None
    };

    Ok((inc_set, exc_set))
}

fn matches_filters(
    path: &Path,
    include_set: Option<&GlobSet>,
    exclude_set: Option<&GlobSet>,
) -> bool {
    let file_name = path.file_name().unwrap_or_default();

    if let Some(exc) = exclude_set {
        if exc.is_match(path) || exc.is_match(file_name) {
            return false;
        }
    }

    if let Some(inc) = include_set {
        return inc.is_match(path) || inc.is_match(file_name);
    }

    true
}

fn collect_files_recursive(
    root: &Path,
    exclude_paths: &[&Path],
    include_set: Option<&GlobSet>,
    exclude_set: Option<&GlobSet>,
) -> Vec<(PathBuf, u64)> {
    let mut files = Vec::new();

    if root.is_file() {
        if !exclude_paths.contains(&root) && matches_filters(root, include_set, exclude_set) {
            if let Ok(meta) = root.metadata() {
                files.push((root.to_path_buf(), meta.len()));
            }
        }
        return files;
    }

    for entry in WalkDir::new(root).follow_links(false).into_iter().flatten() {
        if entry.file_type().is_file() {
            let path = entry.path();
            if exclude_paths.contains(&path) {
                continue;
            }
            if !matches_filters(path, include_set, exclude_set) {
                continue;
            }
            if let Ok(meta) = entry.metadata() {
                files.push((path.to_path_buf(), meta.len()));
            }
        }
    }

    files.sort_by(|a, b| b.1.cmp(&a.1));
    files
}

fn create_multi_progress(quiet: bool) -> MultiProgress {
    let mp = MultiProgress::new();
    if quiet {
        mp.set_draw_target(ProgressDrawTarget::hidden());
    }
    mp
}

async fn hash_file_with_progress(
    file_path: PathBuf,
    file_size: u64,
    secret_key: Arc<Zeroizing<Vec<u8>>>,
    kernel_src: Arc<String>,
    total_pb: ProgressBar,
    file_pb: ProgressBar,
) -> Result<StreamHashReport, Box<dyn std::error::Error + Send + Sync>> {
    let file_start = Instant::now();
    let display_name = file_path.display().to_string();

    file_pb.set_length(file_size);
    file_pb.set_message(
        file_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string(),
    );

    let (filled_tx, mut filled_rx) = mpsc::channel::<ChunkPayload>(2);
    let (empty_tx, mut empty_rx) = mpsc::channel::<Vec<u8>>(2);

    empty_tx.send(vec![0u8; CHUNK_SIZE]).await?;
    empty_tx.send(vec![0u8; CHUNK_SIZE]).await?;

    let reader_path = file_path.clone();

    let reader_handle = tokio::spawn(async move {
        let file = File::open(&reader_path).await?;
        let mut reader = BufReader::with_capacity(CHUNK_SIZE, file);

        while let Some(mut buf) = empty_rx.recv().await {
            let mut total_read = 0;
            while total_read < CHUNK_SIZE {
                let n = reader.read(&mut buf[total_read..]).await?;
                if n == 0 {
                    break;
                }
                total_read += n;
            }

            if total_read == 0 {
                break;
            }

            if filled_tx
                .send(ChunkPayload {
                    buffer: buf,
                    valid_bytes: total_read,
                })
                .await
                .is_err()
            {
                break;
            }
        }

        Ok::<(), std::io::Error>(())
    });

    let mut sha256 = Sha256::new();
    let mut hmac_sha256 = HmacSha256::new_from_slice(secret_key.as_slice())?;
    let mut blake3 = Blake3Hasher::new();
    let mut fnv1a = FnvHasher::default();
    let mut xxhash64 = XxHash64::default();

    let mut gpu_hasher = if !kernel_src.is_empty() {
        GpuStreamHasher::new(&kernel_src, CHUNK_SIZE).ok()
    } else {
        None
    };

    let mut processed_bytes: u64 = 0;

    while let Some(payload) = filled_rx.recv().await {
        let valid_len = payload.valid_bytes;
        processed_bytes += valid_len as u64;

        let (
            returned_buffer,
            ret_sha256,
            ret_hmac,
            ret_blake3,
            ret_fnv1a,
            ret_xxhash64,
            ret_gpu,
        ) = tokio::task::spawn_blocking(move || {
            let chunk = &payload.buffer[..valid_len];

            let ((sha_res, hmac_res), (blake_res, (fnv_res, (xx_res, gpu_res)))) = rayon::join(
                || {
                    rayon::join(
                        || {
                            sha256.update(chunk);
                            sha256
                        },
                        || {
                            hmac_sha256.update(chunk);
                            hmac_sha256
                        },
                    )
                },
                || {
                    rayon::join(
                        || {
                            blake3.update(chunk);
                            blake3
                        },
                        || {
                            rayon::join(
                                || {
                                    fnv1a.write(chunk);
                                    fnv1a
                                },
                                || {
                                    rayon::join(
                                        || {
                                            xxhash64.write(chunk);
                                            xxhash64
                                        },
                                        || {
                                            if let Some(ref mut gpu) = gpu_hasher {
                                                let _ = gpu.update(chunk);
                                            }
                                            gpu_hasher
                                        },
                                    )
                                },
                            )
                        },
                    )
                },
            );

            (
                payload.buffer,
                sha_res,
                hmac_res,
                blake_res,
                fnv_res,
                xx_res,
                gpu_res,
            )
        })
        .await?;

        sha256 = ret_sha256;
        hmac_sha256 = ret_hmac;
        blake3 = ret_blake3;
        fnv1a = ret_fnv1a;
        xxhash64 = ret_xxhash64;
        gpu_hasher = ret_gpu;

        file_pb.inc(valid_len as u64);
        total_pb.inc(valid_len as u64);

        let _ = empty_tx.send(returned_buffer).await;
    }

    reader_handle.await??;
    file_pb.finish_and_clear();

    let elapsed = file_start.elapsed();
    let secs = elapsed.as_secs_f64().max(0.0001);
    let mb_size = processed_bytes as f64 / (1024.0 * 1024.0);
    let speed_mbs = (mb_size / secs * 100.0).round() / 100.0;

    let sha256_bytes = sha256.finalize();
    let hmac_bytes = hmac_sha256.finalize().into_bytes();
    let blake3_hash = blake3.finalize();
    let blake3_bytes = blake3_hash.as_bytes();
    let fnv_val = fnv1a.finish();
    let xx_val = xxhash64.finish();

    let gpu_status = match gpu_hasher {
        Some(gpu) => format!("Активен (сумма GPU: {:#010x})", gpu.finalize()),
        None => "CPU-режим (OpenCL не обнаружен)".to_string(),
    };

    Ok(StreamHashReport {
        filename: display_name,
        total_bytes: processed_bytes,
        elapsed_ms: elapsed.as_millis(),
        speed_mbs,
        sha256_hex: hex::encode(sha256_bytes),
        sha256_base64: BASE64.encode(sha256_bytes),
        hmac_sha256_hex: hex::encode(hmac_bytes),
        hmac_sha256_base64: BASE64.encode(hmac_bytes),
        blake3_hex: hex::encode(blake3_bytes),
        blake3_base64: BASE64.encode(blake3_bytes),
        fnv1a_u64: fnv_val,
        fnv1a_hex: format!("{:#018x}", fnv_val),
        xxhash64_u64: xx_val,
        xxhash64_hex: format!("{:#018x}", xx_val),
        gpu_status,
    })
}

async fn export_report_with_signature(
    output_path: &Path,
    summary: &AuditSummaryReport,
    secret_key: &[u8],
) -> Result<PathBuf, Box<dyn std::error::Error + Send + Sync>> {
    let ext = output_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("json")
        .to_lowercase();

    let report_bytes = match ext.as_str() {
        "csv" => {
            let mut wtr = csv::Writer::from_writer(Vec::new());
            for record in &summary.files {
                wtr.serialize(record)?;
            }
            wtr.into_inner()?
        }
        _ => serde_json::to_string_pretty(summary)?.into_bytes(),
    };

    fs::write(output_path, &report_bytes).await?;

    let signature_hex = sign_bytes_hmac(&report_bytes, secret_key);
    let sig_path = build_signature_path(output_path);
    fs::write(&sig_path, format!("{}\n", signature_hex)).await?;

    Ok(sig_path)
}

async fn run_verification(
    verify_path: &Path,
    secret_key: Arc<Zeroizing<Vec<u8>>>,
    kernel_src: Arc<String>,
    concurrency: usize,
    include_set: Option<&GlobSet>,
    exclude_set: Option<&GlobSet>,
    quiet: bool,
    skip_sig_check: bool,
) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
    let raw_report_bytes = fs::read(verify_path).await?;

    if !skip_sig_check {
        let sig_path = build_signature_path(verify_path);
        let sig_content = match fs::read_to_string(&sig_path).await {
            Ok(content) => content,
            Err(_) => {
                println!(
                    "[FAIL] КРИТИЧЕСКАЯ ОШИБКА: Файл подписи отчёта '{}' не найден! Подлинность отчёта не может быть подтверждена.",
                    sig_path.display()
                );
                return Ok(false);
            }
        };

        if !verify_bytes_hmac(&raw_report_bytes, secret_key.as_slice(), &sig_content) {
            println!(
                "[FAIL] КРИТИЧЕСКАЯ ОШИБКА: Подпись отчёта '{}' недействительна! Файл отчёта был изменён или использован неверный секретный ключ.",
                verify_path.display()
            );
            return Ok(false);
        }

        if !quiet {
            println!(
                "[OK] Криптографическая подпись отчёта '{}' подтверждена.",
                sig_path.display()
            );
        }
    }

    let expected_summary: AuditSummaryReport = serde_json::from_slice(&raw_report_bytes)?;

    let filtered_expected: Vec<StreamHashReport> = expected_summary
        .files
        .into_iter()
        .filter(|f| matches_filters(Path::new(&f.filename), include_set, exclude_set))
        .collect();

    if !quiet {
        println!(
            "Запуск верификации файлов (объектов к проверке: {})...\n",
            filtered_expected.len()
        );
    }

    let mut existing_targets = Vec::new();
    let mut missing_files = Vec::new();

    for expected in filtered_expected {
        let path = PathBuf::from(&expected.filename);
        match fs::metadata(&path).await {
            Ok(meta) if meta.is_file() => {
                existing_targets.push((path, meta.len(), expected));
            }
            _ => {
                missing_files.push(expected.filename);
            }
        }
    }

    let total_bytes: u64 = existing_targets.iter().map(|(_, size, _)| *size).sum();

    let multi_pb = create_multi_progress(quiet);
    let total_pb = multi_pb.add(ProgressBar::new(total_bytes));
    total_pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [Верификация] [{elapsed_precise}] [{wide_bar:.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec})",
        )?
        .progress_chars("#>-"),
    );

    let file_style = ProgressStyle::with_template(
        "  └─ {spinner:.yellow} {msg:<28} [{wide_bar:.white/dim}] {bytes}/{total_bytes} ({bytes_per_sec})",
    )?
    .progress_chars("=> ");

    let semaphore = Arc::new(Semaphore::new(concurrency.max(1)));
    let mut handles = Vec::with_capacity(existing_targets.len());

    for (file_path, file_size, expected_report) in existing_targets {
        let permit = Arc::clone(&semaphore).acquire_owned().await?;
        let key_clone = Arc::clone(&secret_key);
        let kernel_clone = Arc::clone(&kernel_src);
        let total_pb_clone = total_pb.clone();

        let file_pb = multi_pb.add(ProgressBar::new(file_size));
        file_pb.set_style(file_style.clone());

        handles.push(tokio::spawn(async move {
            let actual = hash_file_with_progress(
                file_path,
                file_size,
                key_clone,
                kernel_clone,
                total_pb_clone,
                file_pb,
            )
            .await?;
            drop(permit);
            Ok::<(StreamHashReport, StreamHashReport), Box<dyn std::error::Error + Send + Sync>>((
                expected_report,
                actual,
            ))
        }));
    }

    let mut passed_count = 0;
    let mut failed_details: Vec<(String, Vec<String>)> = Vec::new();

    for missing in missing_files {
        failed_details.push((missing, vec!["Файл отсутствует или удалён с диска".to_string()]));
    }

    for handle in handles {
        let (expected, actual) = handle.await??;
        let mut diffs = Vec::new();

        if expected.total_bytes != actual.total_bytes {
            diffs.push(format!(
                "Размер: ожидалось {} байт, получено {} байт",
                expected.total_bytes, actual.total_bytes
            ));
        }
        if expected.sha256_hex != actual.sha256_hex {
            diffs.push(format!(
                "SHA-256: ожидалось {}, получено {}",
                expected.sha256_hex, actual.sha256_hex
            ));
        }
        if expected.hmac_sha256_hex != actual.hmac_sha256_hex {
            diffs.push(format!(
                "HMAC-SHA256: ожидалось {}, получено {}",
                expected.hmac_sha256_hex, actual.hmac_sha256_hex
            ));
        }
        if expected.blake3_hex != actual.blake3_hex {
            diffs.push(format!(
                "BLAKE3: ожидалось {}, получено {}",
                expected.blake3_hex, actual.blake3_hex
            ));
        }
        if expected.fnv1a_u64 != actual.fnv1a_u64 {
            diffs.push(format!(
                "FNV-1a: ожидалось {}, получено {}",
                expected.fnv1a_u64, actual.fnv1a_u64
            ));
        }
        if expected.xxhash64_u64 != actual.xxhash64_u64 {
            diffs.push(format!(
                "xxHash64: ожидалось {}, получено {}",
                expected.xxhash64_u64, actual.xxhash64_u64
            ));
        }

        if diffs.is_empty() {
            passed_count += 1;
        } else {
            failed_details.push((expected.filename, diffs));
        }
    }

    total_pb.finish_and_clear();
    multi_pb.clear()?;

    if failed_details.is_empty() {
        println!(
            "[OK] Верификация пройдена (проверено файлов: {}).",
            passed_count
        );
        Ok(true)
    } else {
        println!(
            "[FAIL] Ошибки верификации! Успешно: {} | С расхождениями: {}",
            passed_count,
            failed_details.len()
        );
        for (filename, reasons) in &failed_details {
            println!("  Файл: {}", filename);
            for reason in reasons {
                println!("    -> {}", reason);
            }
        }
        Ok(false)
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = CliArgs::parse();

    if let Some(gen_key_path) = &args.gen_key {
        let target = gen_key_path.clone();
        let force = args.force;
        tokio::task::spawn_blocking(move || generate_csprng_key_file(&target, force)).await??;

        if !args.quiet {
            println!(
                "[OK] Криптостойкий 256-битный ключ (CSPRNG ОС) сохранён в '{}' (права 0600).",
                gen_key_path.display()
            );
        }
        return Ok(());
    }

    let global_start = Instant::now();

    let secret_key = Arc::new(load_secret_key(&args.secret_source, args.quiet).await?);
    let (include_set, exclude_set) = build_filter_sets(&args.include, &args.exclude)?;
    let kernel_src = Arc::new(fs::read_to_string(&args.kernel).await.unwrap_or_default());

    if let Some(verify_path) = &args.verify {
        let is_valid = run_verification(
            verify_path,
            secret_key,
            kernel_src,
            args.concurrency,
            include_set.as_ref(),
            exclude_set.as_ref(),
            args.quiet,
            args.no_sig,
        )
        .await?;

        if !args.quiet {
            println!("Время проверки: {:.2?}", global_start.elapsed());
        }

        if !is_valid {
            process::exit(1);
        }
        return Ok(());
    }

    let scan_path = args.path.clone();
    let exclude_out = args.output.clone();
    let exclude_key_file = args.secret_source.key_file.clone();

    let files = tokio::task::spawn_blocking(move || {
        let mut excluded: Vec<&Path> = Vec::new();
        let sig_path_buf;

        if let Some(ref out_path) = exclude_out {
            excluded.push(out_path.as_path());
            sig_path_buf = build_signature_path(out_path);
            excluded.push(sig_path_buf.as_path());
        }
        if let Some(ref key_path) = exclude_key_file {
            excluded.push(key_path.as_path());
        }

        collect_files_recursive(
            &scan_path,
            &excluded,
            include_set.as_ref(),
            exclude_set.as_ref(),
        )
    })
    .await?;

    if files.is_empty() {
        if !args.quiet {
            println!(
                "Файлы по пути '{}' с заданными фильтрами не найдены.",
                args.path.display()
            );
        }
        return Ok(());
    }

    let total_bytes: u64 = files.iter().map(|(_, size)| *size).sum();
    let total_files = files.len();

    if !args.quiet {
        println!(
            "Найдено файлов: {} | Общий объём: {:.2} МБ\n",
            total_files,
            total_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    let multi_pb = create_multi_progress(args.quiet);
    let total_pb = multi_pb.add(ProgressBar::new(total_bytes));
    total_pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [Общий прогресс] [{elapsed_precise}] [{wide_bar:.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA: {eta})",
        )?
        .progress_chars("#>-"),
    );

    let file_style = ProgressStyle::with_template(
        "  └─ {spinner:.yellow} {msg:<28} [{wide_bar:.white/dim}] {bytes}/{total_bytes} ({bytes_per_sec})",
    )?
    .progress_chars("=> ");

    let semaphore = Arc::new(Semaphore::new(args.concurrency.max(1)));
    let mut handles = Vec::with_capacity(total_files);

    for (file_path, file_size) in files {
        let permit = Arc::clone(&semaphore).acquire_owned().await?;
        let key_clone = Arc::clone(&secret_key);
        let kernel_clone = Arc::clone(&kernel_src);
        let total_pb_clone = total_pb.clone();

        let file_pb = multi_pb.add(ProgressBar::new(file_size));
        file_pb.set_style(file_style.clone());

        handles.push(tokio::spawn(async move {
            let res = hash_file_with_progress(
                file_path,
                file_size,
                key_clone,
                kernel_clone,
                total_pb_clone,
                file_pb,
            )
            .await;
            drop(permit);
            res
        }));
    }

    let mut reports = Vec::with_capacity(total_files);
    for handle in handles {
        reports.push(handle.await??);
    }

    total_pb.finish_and_clear();
    multi_pb.clear()?;

    reports.sort_by(|a, b| a.filename.cmp(&b.filename));

    if !args.quiet {
        for report in &reports {
            let mb_size = report.total_bytes as f64 / (1024.0 * 1024.0);
            println!("==================================================================");
            println!(
                "Файл: {} | Размер: {:.2} МБ | Скорость: {:.2} МБ/с",
                report.filename, mb_size, report.speed_mbs
            );
            println!("------------------------------------------------------------------");
            println!("SHA-256 (Hex):     {}", report.sha256_hex);
            println!("SHA-256 (Base64):  {}", report.sha256_base64);
            println!("HMAC-256 (Hex):    {}", report.hmac_sha256_hex);
            println!("HMAC-256 (Base64): {}", report.hmac_sha256_base64);
            println!("BLAKE3 (Hex):      {}", report.blake3_hex);
            println!("BLAKE3 (Base64):   {}", report.blake3_base64);
            println!("FNV-1a (u64):      {} (Hex: {})", report.fnv1a_u64, report.fnv1a_hex);
            println!("xxHash64 (u64):    {} (Hex: {})", report.xxhash64_u64, report.xxhash64_hex);
            println!("GPU статус:        {}", report.gpu_status);
        }
    }

    let total_elapsed = global_start.elapsed();
    let total_mb = total_bytes as f64 / (1024.0 * 1024.0);
    let avg_speed_mbs = (total_mb / total_elapsed.as_secs_f64().max(0.0001) * 100.0).round() / 100.0;

    if !args.quiet {
        println!("==================================================================");
    }
    println!(
        "ИТОГО: Обработано {} файлов ({:.2} МБ) за {:.2?} | Средняя скорость: {:.2} МБ/с",
        reports.len(),
        total_mb,
        total_elapsed,
        avg_speed_mbs
    );

    if let Some(output_path) = &args.output {
        let summary = AuditSummaryReport {
            total_files: reports.len(),
            total_bytes,
            total_elapsed_ms: total_elapsed.as_millis(),
            average_speed_mbs: avg_speed_mbs,
            files: reports,
        };

        let sig_path =
            export_report_with_signature(output_path, &summary, secret_key.as_slice()).await?;
        if !args.quiet {
            println!("Отчёт сохранён:  {}", output_path.display());
            println!("Подпись отчёта:  {}", sig_path.display());
        }
    }

    Ok(())
}

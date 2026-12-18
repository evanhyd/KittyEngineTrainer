pub mod params;
pub mod optimizer;
pub mod runner;
pub mod deployer;

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use serde::{Deserialize, Serialize};

use params::{
    format_discrete_param, load_config_yaml, write_search_config,
    ParamType, SEARCH_PARAMS,
};
use optimizer::SpsaOptimizer;
use runner::{CutechessRunner, CutechessRunnerConfig, SprtDecisionType, should_promote_spsa};
use deployer::Deployer;

use crate::config::{default_engine_path, resolve_engine_path};

fn default_cutechess_path() -> String {
    "C:/Users/evanh/works/software/cutechess/cutechess-cli.exe".to_string()
}
fn default_engine_cli_flags() -> String {
    "--mode bullet".to_string()
}
fn default_book_path() -> String {
    "C:/Users/evanh/works/software/cutechess/book/book.bin".to_string()
}
fn default_tc() -> String {
    "10+1".to_string()
}
fn default_concurrency() -> usize {
    12
}
fn default_games_per_iter() -> usize {
    24
}
fn default_book_depth() -> usize {
    1
}
fn default_draw_movenumber() -> usize {
    40
}
fn default_draw_movecount() -> usize {
    20
}
fn default_draw_score() -> i32 {
    10
}
fn default_resign_movecount() -> usize {
    10
}
fn default_resign_score() -> i32 {
    500
}
fn default_max_moves() -> usize {
    200
}
fn default_sprt_elo0() -> f64 {
    0.0
}
fn default_sprt_elo1() -> f64 {
    10.0
}
fn default_sprt_alpha() -> f64 {
    0.05
}
fn default_sprt_beta() -> f64 {
    0.10
}
fn default_sprt_max_rounds() -> usize {
    200
}
fn default_verify_interval() -> usize {
    25
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpsaSettings {
    #[serde(default = "default_cutechess_path")]
    pub cutechess_path: String,
    #[serde(default = "default_engine_path", alias = "engine_name", alias = "engine")]
    pub engine_path: String,
    #[serde(default = "default_engine_cli_flags")]
    pub engine_cli_flags: String,
    #[serde(default = "default_book_path")]
    pub book_path: String,
    #[serde(default = "default_tc")]
    pub time_control: String,
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    #[serde(default = "default_games_per_iter")]
    pub games_per_iteration: usize,
    #[serde(default = "default_book_depth")]
    pub book_depth: usize,
    #[serde(default = "default_draw_movenumber")]
    pub draw_movenumber: usize,
    #[serde(default = "default_draw_movecount")]
    pub draw_movecount: usize,
    #[serde(default = "default_draw_score")]
    pub draw_score: i32,
    #[serde(default = "default_resign_movecount")]
    pub resign_movecount: usize,
    #[serde(default = "default_resign_score")]
    pub resign_score: i32,
    #[serde(default = "default_max_moves")]
    pub max_moves: usize,
    #[serde(default = "default_sprt_elo0")]
    pub sprt_elo0: f64,
    #[serde(default = "default_sprt_elo1")]
    pub sprt_elo1: f64,
    #[serde(default = "default_sprt_alpha")]
    pub sprt_alpha: f64,
    #[serde(default = "default_sprt_beta")]
    pub sprt_beta: f64,
    #[serde(default = "default_sprt_max_rounds")]
    pub sprt_max_rounds: usize,
    #[serde(default = "default_verify_interval")]
    pub verify_interval_iterations: usize,
}

impl Default for SpsaSettings {
    fn default() -> Self {
        Self {
            cutechess_path: default_cutechess_path(),
            engine_path: default_engine_path(),
            engine_cli_flags: default_engine_cli_flags(),
            book_path: default_book_path(),
            time_control: default_tc(),
            concurrency: default_concurrency(),
            games_per_iteration: default_games_per_iter(),
            book_depth: default_book_depth(),
            draw_movenumber: default_draw_movenumber(),
            draw_movecount: default_draw_movecount(),
            draw_score: default_draw_score(),
            resign_movecount: default_resign_movecount(),
            resign_score: default_resign_score(),
            max_moves: default_max_moves(),
            sprt_elo0: default_sprt_elo0(),
            sprt_elo1: default_sprt_elo1(),
            sprt_alpha: default_sprt_alpha(),
            sprt_beta: default_sprt_beta(),
            sprt_max_rounds: default_sprt_max_rounds(),
            verify_interval_iterations: default_verify_interval(),
        }
    }
}

impl SpsaSettings {
    pub fn resolve_engine(&self) -> (PathBuf, PathBuf) {
        resolve_engine_path(&self.engine_path)
    }

    pub fn load_or_default() -> Self {
        crate::config::TrainerConfig::load_or_default().spsa
    }
}

pub struct SPSATuner {
    pub settings: SpsaSettings,
    pub runner: CutechessRunner,
    pub optimizer: SpsaOptimizer,
    pub deployer: Deployer,
    pub state_dir: PathBuf,
    pub logs_dir: PathBuf,
}

impl SPSATuner {
    pub fn new() -> Self {
        let settings = SpsaSettings::load_or_default();
        let state_dir = PathBuf::from("state");
        let logs_dir = PathBuf::from("logs");
        let history_dir = PathBuf::from("history");

        let _ = fs::create_dir_all(&state_dir);
        let _ = fs::create_dir_all(&logs_dir);
        let _ = fs::create_dir_all(&history_dir);

        let (engine_path, engine_dir) = settings.resolve_engine();

        // Parse engine CLI args (filtering out --search_config to prevent collisions)
        let mut cli_args = Vec::new();
        let mut skip_next = false;
        for token in settings.engine_cli_flags.split_whitespace() {
            if skip_next {
                skip_next = false;
                continue;
            }
            if token == "--search_config" || token == "-search_config" {
                skip_next = true;
                continue;
            }
            if token.starts_with("--search_config=") {
                continue;
            }
            cli_args.push(token.to_string());
        }

        let runner_cfg = CutechessRunnerConfig {
            cutechess_path: PathBuf::from(&settings.cutechess_path),
            engine_path,
            engine_dir: engine_dir.clone(),
            engine_cli_args: cli_args,
            book_path: PathBuf::from(&settings.book_path),
            book_depth: settings.book_depth,
            time_control: settings.time_control.clone(),
            concurrency: settings.concurrency,
            draw_movenumber: settings.draw_movenumber,
            draw_movecount: settings.draw_movecount,
            draw_score: settings.draw_score,
            resign_movecount: settings.resign_movecount,
            resign_score: settings.resign_score,
            max_moves: settings.max_moves,
        };

        let runner = CutechessRunner::new(runner_cfg);
        let engine_config_path = engine_dir.join("search_config.yaml");
        let deployer = Deployer::new(&engine_config_path, &history_dir);

        // Load initial theta from search_config.yaml in the engine's directory
        let initial_cfg = load_config_yaml(&engine_config_path).unwrap_or_default();

        let state_path = state_dir.join("spsa_state.json");
        let optimizer = SpsaOptimizer::new(
            initial_cfg,
            0.602,
            0.101,
            1.0,
            1.0,
            400.0,
            state_path,
        );

        Self {
            settings,
            runner,
            optimizer,
            deployer,
            state_dir,
            logs_dir,
        }
    }

    pub fn verify_and_deploy_if_better(
        &mut self,
        deployed_theta: &HashMap<String, f64>,
    ) -> Result<bool, String> {
        let diffs = self.deployer.get_parameter_diff(deployed_theta, &self.optimizer.theta);
        if diffs.is_empty() {
            return Ok(false);
        }

        let cand_yaml = self.state_dir.join("candidate.yaml");
        let base_yaml = self.state_dir.join("deployed_baseline.yaml");
        write_search_config(&self.optimizer.theta, &cand_yaml)?;
        write_search_config(deployed_theta, &base_yaml)?;

        let sprt_pgn = self.logs_dir.join(format!("sprt_verify_iter_{}.pgn", self.optimizer.iteration));
        let Some(result) = self.runner.run_sprt_verification(
            "Candidate_SPSA",
            &cand_yaml,
            "Deployed_Baseline",
            &base_yaml,
            self.settings.sprt_elo0,
            self.settings.sprt_elo1,
            self.settings.sprt_alpha,
            self.settings.sprt_beta,
            self.settings.sprt_max_rounds,
            Some(&sprt_pgn),
        )? else {
            println!("  🛑 SPRT verification interrupted; retaining current search_config.yaml.");
            return Ok(false);
        };

        let is_promoted = should_promote_spsa(&result, self.settings.sprt_elo1);

        let verdict_icon = if is_promoted { "🏆" } else { "🛡️" };
        let verdict_label = match result.decision {
            SprtDecisionType::AcceptedH1 => "ACCEPT H1",
            SprtDecisionType::AcceptedH0 => "REJECT H0",
            SprtDecisionType::Inconclusive => if is_promoted { "PROMOTE" } else { "REJECT" },
        };
        let pct = if result.total_games > 0 {
            (result.wins as f64 + 0.5 * result.draws as f64) / result.total_games as f64 * 100.0
        } else {
            0.0
        };
        println!(
            "  {} [SPRT] {} | +{} -{} ={} ({:.1}%, {}g) | Elo: {:+.1} +/- {:.1} | LLR: {:+.2}",
            verdict_icon, verdict_label, result.wins, result.losses, result.draws, pct, result.total_games,
            result.elo_diff, result.elo_error, result.llr
        );

        if is_promoted {
            let stats_summary = format!(
                "+{} -{} ={} ({}g) | Elo: {:+.1} +/- {:.1} | LLR: {:+.2}",
                result.wins, result.losses, result.draws, result.total_games, result.elo_diff, result.elo_error, result.llr
            );
            let reason = if result.decision == SprtDecisionType::AcceptedH1 {
                "SPRT Accepted H1"
            } else {
                "Net Elo edge >= sprt_elo1"
            };
            self.deployer.deploy(&self.optimizer.theta, reason, self.optimizer.iteration, Some(&stats_summary))?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn run_loop(&mut self, max_iterations: Option<usize>) {
        use std::io::Write;
        use std::sync::mpsc;
        use std::time::{Instant, SystemTime, UNIX_EPOCH};

        let num_workers = self.runner.config.concurrency.max(1);
        let iter_range = match max_iterations {
            Some(max_it) => format!("{}..{}", self.optimizer.iteration + 1, max_it),
            None => format!("{}..∞", self.optimizer.iteration + 1),
        };
        println!("================================================================================");
        println!(
            "SPSA Tuner (Async Pool) | Iter {} ({}g) | 2g pairs x {} workers | TC {}",
            iter_range,
            self.optimizer.total_games,
            num_workers,
            self.runner.config.time_control,
        );
        println!(
            "  SPRT: Elo [{}, {}] (a={}, b={}, max {}g, every {} iters) | Config: {} (Ctrl+C to stop)",
            self.settings.sprt_elo0,
            self.settings.sprt_elo1,
            self.settings.sprt_alpha,
            self.settings.sprt_beta,
            self.settings.sprt_max_rounds * 2,
            self.settings.verify_interval_iterations,
            self.deployer.engine_config_path.display(),
        );
        println!("================================================================================");

        crate::signal::clear_stop_files();
        crate::signal::init();

        struct WorkerJob {
            deltas: HashMap<String, i32>,
            theta_plus: HashMap<String, f64>,
            theta_minus: HashMap<String, f64>,
            seed: u32,
        }
        struct WorkerResult {
            worker_id: usize,
            deltas: HashMap<String, i32>,
            result: Result<Option<runner::MatchResult>, String>,
        }

        let (result_tx, result_rx) = mpsc::channel::<WorkerResult>();
        let mut job_txs: Vec<mpsc::Sender<WorkerJob>> = Vec::with_capacity(num_workers);
        let mut handles = Vec::with_capacity(num_workers);

        for worker_id in 0..num_workers {
            let (job_tx, job_rx) = mpsc::channel::<WorkerJob>();
            let res_tx = result_tx.clone();
            let runner = self.runner.clone();
            let plus_yaml = self.state_dir.join(format!("worker_{}_plus.yaml", worker_id));
            let minus_yaml = self.state_dir.join(format!("worker_{}_minus.yaml", worker_id));

            let handle = std::thread::spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    if crate::signal::is_stop_requested() {
                        break;
                    }
                    let outcome = write_search_config(&job.theta_plus, &plus_yaml)
                        .and_then(|()| write_search_config(&job.theta_minus, &minus_yaml))
                        .and_then(|()| runner.run_spsa_pair(&plus_yaml, &minus_yaml, job.seed));

                    if res_tx.send(WorkerResult {
                        worker_id,
                        deltas: job.deltas,
                        result: outcome,
                    }).is_err() {
                        break;
                    }
                }
                let _ = fs::remove_file(&plus_yaml);
                let _ = fs::remove_file(&minus_yaml);
            });

            job_txs.push(job_tx);
            handles.push(handle);
        }
        drop(result_tx);

        let seed_base = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
        let mut next_seed_counter: u64 = 0;

        let verify_interval = self.settings.verify_interval_iterations;
        let mut next_verify_iter = if verify_interval > 0 {
            ((self.optimizer.iteration / verify_interval) + 1) * verify_interval
        } else {
            usize::MAX
        };

        let mut in_flight: usize = 0;
        let mut draining_for_verify = false;
        let mut stop_on_error = false;
        let mut idle_workers: Vec<usize> = (0..num_workers).collect();
        let current_theta_path = self.state_dir.join("current_theta.yaml");

        let session_start = Instant::now();
        let mut session_games: usize = 0;
        let mut window_wins: usize = 0;
        let mut window_losses: usize = 0;
        let mut window_draws: usize = 0;

        let render_status = |iter: usize,
                             next_verify: usize,
                             total_games: usize,
                             w: usize,
                             l: usize,
                             d: usize,
                             s_games: usize,
                             (ak, ck): (f64, f64),
                             active: usize,
                             draining: bool| {
            let mins = session_start.elapsed().as_secs_f64() / 60.0;
            let gpm = if mins > 1e-6 { s_games as f64 / mins } else { 0.0 };
            let target_str = if next_verify == usize::MAX {
                "∞".to_string()
            } else {
                next_verify.to_string()
            };
            let state_tag = if draining { " [draining]" } else { "" };
            print!(
                "\r[SPSA] Iter {}/{} | {}g (+{} -{} ={}) | {:.1} g/m | ak={:.3} ck={:.2} | workers={}/{}{}   ",
                iter, target_str, total_games, w, l, d, gpm, ak, ck, active, num_workers, state_tag
            );
            let _ = std::io::stdout().flush();
        };

        // Dispatch helper closure via macro/loop
        let mut dispatch_idle = |optimizer: &mut SpsaOptimizer,
                                 idle: &mut Vec<usize>,
                                 in_flight_cnt: &mut usize,
                                 draining: bool| {
            while let Some(wid) = idle.pop() {
                if draining || crate::signal::is_stop_requested() {
                    idle.push(wid);
                    break;
                }
                if let Some(max_it) = max_iterations
                    && optimizer.iteration + *in_flight_cnt >= max_it
                {
                    idle.push(wid);
                    break;
                }
                let (deltas, theta_plus, theta_minus) = optimizer.generate_perturbations();
                next_seed_counter += 1;
                let seed = ((seed_base ^ next_seed_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15)) as u32).max(1);
                if job_txs[wid].send(WorkerJob { deltas, theta_plus, theta_minus, seed }).is_ok() {
                    *in_flight_cnt += 1;
                }
            }
        };

        dispatch_idle(&mut self.optimizer, &mut idle_workers, &mut in_flight, draining_for_verify);
        render_status(
            self.optimizer.iteration,
            next_verify_iter,
            self.optimizer.total_games,
            window_wins,
            window_losses,
            window_draws,
            session_games,
            self.optimizer.get_step_sizes(self.optimizer.iteration),
            in_flight,
            draining_for_verify,
        );

        while in_flight > 0 {
            let Ok(done) = result_rx.recv() else {
                break;
            };
            in_flight -= 1;
            idle_workers.push(done.worker_id);

            match done.result {
                Ok(Some(match_res)) => {
                    self.optimizer.update(&done.deltas, match_res.score_diff, match_res.total_games, match_res.elo_diff);
                    let _ = write_search_config(&self.optimizer.theta, &current_theta_path);
                    session_games += match_res.total_games;
                    window_wins += match_res.wins;
                    window_losses += match_res.losses;
                    window_draws += match_res.draws;

                    if verify_interval > 0 && self.optimizer.iteration >= next_verify_iter {
                        draining_for_verify = true;
                    }
                }
                Ok(None) => {
                    // Interrupted cleanly by stop request
                }
                Err(e) => {
                    eprintln!("\n⚠️ SPSA worker {} failed: {}", done.worker_id, e);
                    stop_on_error = true;
                }
            }

            if stop_on_error || crate::signal::is_stop_requested() {
                continue;
            }

            if draining_for_verify {
                // Only wait for all workers to complete before running SPRT verification
                if in_flight == 0 {
                    println!();
                    let deployed_theta = self.deployer.get_deployed_config();
                    let diffs = self.deployer.get_parameter_diff(&deployed_theta, &self.optimizer.theta);
                    if !diffs.is_empty()
                        && let Err(e) = self.verify_and_deploy_if_better(&deployed_theta)
                    {
                        eprintln!("\n⚠️ SPRT verification failed: {}", e);
                        break;
                    }
                    draining_for_verify = false;
                    window_wins = 0;
                    window_losses = 0;
                    window_draws = 0;
                    while next_verify_iter <= self.optimizer.iteration {
                        next_verify_iter += verify_interval;
                    }
                    dispatch_idle(&mut self.optimizer, &mut idle_workers, &mut in_flight, false);
                }
            } else {
                dispatch_idle(&mut self.optimizer, &mut idle_workers, &mut in_flight, false);
            }

            render_status(
                self.optimizer.iteration,
                next_verify_iter,
                self.optimizer.total_games,
                window_wins,
                window_losses,
                window_draws,
                session_games,
                self.optimizer.get_step_sizes(self.optimizer.iteration),
                in_flight,
                draining_for_verify,
            );
        }

        // Drop job channels so workers exit cleanly, then join
        drop(job_txs);
        for h in handles {
            let _ = h.join();
        }

        crate::signal::clear_stop_files();
        println!("\nSPSA Tuner stopped cleanly at completed iteration {} ({}g, next run starts #{}).",
            self.optimizer.iteration, self.optimizer.total_games, self.optimizer.iteration + 1);
    }

    pub fn status(&self) {
        println!("================================================================================");
        println!("KITTYENGINE SPSA TUNER STATUS");
        println!("================================================================================");
        println!("  Current Iteration : {}", self.optimizer.iteration);
        println!("  Total Games Played: {}", self.optimizer.total_games);
        println!("  Engine Binary     : {}", self.runner.config.engine_path.display());
        println!("  Engine Directory  : {}", self.runner.config.engine_dir.display());
        println!("  Engine CLI Args   : {:?}", self.runner.config.engine_cli_args);
        println!("  Engine Config     : {}", self.deployer.engine_config_path.display());
        println!("  Time Control      : {}", self.runner.config.time_control);
        println!("  Concurrency       : {} parallel games", self.runner.config.concurrency);
        println!();

        let deployed_theta = self.deployer.get_deployed_config();
        let current_theta = &self.optimizer.theta;

        println!("{:<36} | {:<12} | {:<10} | {:<10} | {:<8} | {:<6}", "Parameter", "Current SPSA", "Discrete", "Deployed", "Status", "Tuning");
        println!("{:-<36}-+-{:-<12}-+-{:-<10}-+-{:-<10}-+-{:-<8}-+-{:-<6}", "", "", "", "", "", "");

        for p in SEARCH_PARAMS {
            let k = p.full_key();
            let cur = current_theta.get(&k).copied().unwrap_or(p.default_val);
            let dep = deployed_theta.get(&k).copied().unwrap_or(p.default_val);

            let cur_disc = format_discrete_param(&k, cur);
            let dep_disc = format_discrete_param(&k, dep);

            let status = if cur_disc == dep_disc { "MATCH" } else { "MODIFIED" };
            let tuning = if p.active { "ACTIVE" } else { "FIXED" };

            let cur_str = match p.param_type {
                ParamType::Int => format!("{:.4}", cur),
                ParamType::Float => format!("{:.5}", cur),
            };

            println!("{:<36} | {:<12} | {:<10} | {:<10} | {:<8} | {:<6}", k, cur_str, cur_disc, dep_disc, status, tuning);
        }

        if self.deployer.deploy_log_path.exists()
            && let Ok(log_text) = fs::read_to_string(&self.deployer.deploy_log_path)
        {
            let lines: Vec<&str> = log_text.lines().collect();
            let tail = if lines.len() > 15 { &lines[lines.len() - 15..] } else { &lines[..] };
            println!("\nRecent Deployments:\n{}", tail.join("\n"));
        }
    }

    pub fn verify(&mut self) -> Result<(), String> {
        println!("Running manual SPRT verification of current SPSA parameters vs {}...", self.deployer.engine_config_path.display());
        let deployed_theta = self.deployer.get_deployed_config();
        self.verify_and_deploy_if_better(&deployed_theta)?;
        Ok(())
    }

    pub fn deploy_now(&mut self) -> Result<(), String> {
        println!("Force deploying current SPSA parameters to {}...", self.deployer.engine_config_path.display());
        self.deployer.deploy(
            &self.optimizer.theta,
            "Manual force deployment via CLI",
            self.optimizer.iteration,
            None,
        )?;
        Ok(())
    }

    pub fn reset(&mut self, force: bool) -> Result<(), String> {
        if !force {
            print!("Are you sure you want to reset SPSA state to {}? [y/N]: ", self.deployer.engine_config_path.display());
            let _ = std::io::Write::flush(&mut std::io::stdout());
            let mut input = String::new();
            if std::io::stdin().read_line(&mut input).is_ok()
                && !input.trim().eq_ignore_ascii_case("y")
            {
                println!("Reset aborted.");
                return Ok(());
            }
        }

        let deployed_theta = self.deployer.get_deployed_config();
        self.optimizer.theta.clear();
        for p in SEARCH_PARAMS {
            let key = p.full_key();
            let val = deployed_theta.get(&key).copied().unwrap_or(p.default_val);
            self.optimizer.theta.insert(key, val);
        }
        self.optimizer.iteration = 0;
        self.optimizer.total_games = 0;
        self.optimizer.history.clear();
        self.optimizer.save_state()?;

        println!("SPSA state reset cleanly to {}.", self.deployer.engine_config_path.display());
        Ok(())
    }
}

pub fn run_spsa_cli(args: &[String]) {
    let subcmd = args.get(2).map(|s| s.as_str()).unwrap_or("run");

    let mut tuner = SPSATuner::new();

    match subcmd {
        "run" => {
            let mut iterations: Option<usize> = None;
            let mut games = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--iterations" | "-i" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                            iterations = Some(v);
                            i += 1;
                        }
                    }
                    "--games" | "-g" => {
                        if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                            games = Some(v);
                            i += 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            if let Some(g) = games {
                tuner.settings.games_per_iteration = g;
            }
            tuner.run_loop(iterations);
        }
        "status" => {
            tuner.status();
        }
        "verify" => {
            if let Err(e) = tuner.verify() {
                eprintln!("Verification failed: {}", e);
            }
        }
        "deploy" => {
            if let Err(e) = tuner.deploy_now() {
                eprintln!("Deployment failed: {}", e);
            }
        }
        "reset" => {
            let force = args.iter().any(|a| a == "--force" || a == "-f");
            if let Err(e) = tuner.reset(force) {
                eprintln!("Reset failed: {}", e);
            }
        }
        "help" | "--help" | "-h" => {
            println!("KittyEngine SPSA Parameter Optimizer & Auto-Deployer");
            println!("Usage: cargo run --release -- spsa <command> [OPTIONS]");
            println!();
            println!("Commands:");
            println!("  run [--iterations N] [--games G]   Run continuous SPSA optimization loop");
            println!("  status                             Display parameter comparison & tuning telemetry");
            println!("  verify                             Run SPRT verification against engine/search_config.yaml and deploy if superior");
            println!("  deploy                             Force deploy current SPSA parameters to engine/search_config.yaml");
            println!("  reset [--force]                    Reset SPSA parameters to engine/search_config.yaml");
        }
        other => {
            eprintln!("Unknown SPSA subcommand: '{}'", other);
            println!("Available subcommands: run, status, verify, deploy, reset");
        }
    }
}

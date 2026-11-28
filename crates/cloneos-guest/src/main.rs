use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use cloneos_guest::{inspect_path, render_grid_or_crop, slice_records};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "cloneos-guest", about = "CloneOS In-Container Bio-ACI Binary")]
struct Cli {
    #[command(subcommand)]
    cmd: GuestCommand,
}

#[derive(Subcommand)]
enum GuestCommand {
    /// Inspect biological dataset schema, genome build, coordinate system, and matrix scale
    Inspect { path: PathBuf },
    /// Stream bounded records (<=100 rows) or genomic regions
    Slice {
        path: PathBuf,
        #[arg(long)]
        region: Option<String>,
        #[arg(long, default_value_t = 25)]
        limit: usize,
    },
    /// Overlay normalized coordinate grid / kDa ruler and optionally crop scientific figures
    GridCrop {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, help = "Normalized x1,y1,x2,y2 in 0.0..1.0")]
        crop: Option<String>,
        #[arg(long, default_value_t = false)]
        invert: bool,
    },
}

fn parse_crop_arg(raw: &str) -> Result<[f32; 4]> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 4 {
        return Err(anyhow!(
            "Invalid --crop '{raw}': expected 4 comma-separated floats x1,y1,x2,y2 in 0.0..1.0"
        ));
    }
    let mut out = [0.0f32; 4];
    for (i, p) in parts.iter().enumerate() {
        out[i] = p
            .trim()
            .parse::<f32>()
            .map_err(|_| anyhow!("Invalid float '{}' in --crop '{raw}'", p.trim()))?;
    }
    Ok(out)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        GuestCommand::Inspect { path } => {
            let report = inspect_path(&path)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        GuestCommand::Slice {
            path,
            region,
            limit,
        } => {
            let rows = slice_records(&path, region.as_deref(), limit)?;
            for r in rows {
                println!("{r}");
            }
        }
        GuestCommand::GridCrop {
            input,
            output,
            crop,
            invert,
        } => {
            let bbox = crop.as_deref().map(parse_crop_arg).transpose()?;
            let res = render_grid_or_crop(&input, &output, bbox, invert)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
    }
    Ok(())
}

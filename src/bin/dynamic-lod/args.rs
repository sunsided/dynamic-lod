//! The command line.

use crate::Place;
use dynamic_lod::Shading;
use game_toolkit::prelude::{Result, anyhow};
use std::path::PathBuf;

/// The mesh that comes with the repository.
const DEFAULT_MESH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/triceratops.mesh");

/// What the app starts with.
#[derive(Clone, Debug, PartialEq)]
pub struct Args {
    /// The mesh file to show.
    pub mesh: PathBuf,
    /// Where the camera starts.
    pub place: Place,
    /// Choose the detail for this place instead of for the camera.
    pub hold: Option<Place>,
    /// What the surface colour shows.
    pub shading: Shading,
    /// Draw triangle edges.
    pub edges: bool,
    /// Shade each triangle flat.
    pub flat: bool,
    /// Leave out what the camera can't see.
    pub culling: bool,
    /// The allowed error in pixels.
    pub error: f32,
    /// Save the window to this PNG file and quit.
    pub screenshot: Option<PathBuf>,
}

impl Args {
    /// Reads the arguments after the program's name.
    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Self> {
        let mut parsed = Self {
            mesh: DEFAULT_MESH.into(),
            place: Place::Skull,
            hold: None,
            shading: Shading::Material,
            edges: false,
            flat: false,
            culling: true,
            error: 0.5,
            screenshot: None,
        };
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| anyhow::anyhow!("{arg} needs a value"))
            };
            match arg.as_str() {
                "--place" => parsed.place = place(&value()?)?,
                "--hold" => parsed.hold = Some(place(&value()?)?),
                "--sizes" => parsed.shading = Shading::Size,
                "--clusters" => parsed.shading = Shading::Cluster,
                "--edges" => parsed.edges = true,
                "--flat" => parsed.flat = true,
                "--no-culling" => parsed.culling = false,
                "--error" => parsed.error = value()?.parse()?,
                "--screenshot" => parsed.screenshot = Some(value()?.into()),
                option if option.starts_with('-') => anyhow::bail!("unknown option {option}"),
                mesh => parsed.mesh = mesh.into(),
            }
        }

        Ok(parsed)
    }
}

/// The place with a name, in any case.
fn place(name: &str) -> Result<Place> {
    Place::ALL
        .into_iter()
        .find(|p| p.name().eq_ignore_ascii_case(name))
        .ok_or_else(|| anyhow::anyhow!("unknown place {name}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parses a command line that is split at spaces.
    fn parse(line: &str) -> Result<Args> {
        Args::parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn options_are_read() {
        let args = parse("a.mesh --place tail --hold skull --sizes --no-culling --error 2.5")
            .expect("valid");
        assert_eq!(args.mesh, PathBuf::from("a.mesh"));
        assert_eq!((args.place, args.hold), (Place::Tail, Some(Place::Skull)));
        assert_eq!(args.shading, Shading::Size);
        assert!(!args.culling);
        assert!((args.error - 2.5).abs() < 1e-6);
    }

    #[test]
    fn bad_options_are_errors() {
        for line in ["--place", "--place moon", "--error x", "--what"] {
            assert!(parse(line).is_err(), "{line}");
        }
    }
}

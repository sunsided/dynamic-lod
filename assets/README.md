# triceratops.mesh

*Triceratops horridus* Marsh, 1889, a skeleton in the Smithsonian's National Museum of Natural
History, reduced from the museum's 3D scan of 43 million triangles to 3 million.

The file also holds the levels of detail, in the format of `src/file.rs`.

- Source: [Smithsonian 3D](https://3d.si.edu/object/3d/triceratops-horridus-marsh-1889:d8c623be-4ebc-11ea-b77f-2e728ce88125),
  record `edanmdm:nmnhpaleobiology_3572783`
- Licence: [CC0](https://creativecommons.org/publicdomain/zero/1.0/), as the record's
  `usage.access` field states in the Smithsonian Open Access API
- Changes: fewer triangles, the textures' colour and occlusion stored per vertex, +Y up

`task bake` downloads the scan and rebuilds the file.

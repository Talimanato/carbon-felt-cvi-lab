declare module 'occt-import-js' {
  type Mesh = {
    attributes: { position: { array: number[] } };
    index: { array: number[] };
  };

  export default function load(options: { locateFile: (filename: string) => string }): Promise<{
    ReadStepFile(data: Uint8Array, options: { linearUnit: 'millimeter' }): {
      success: boolean;
      meshes: Mesh[];
    };
  }>;
}

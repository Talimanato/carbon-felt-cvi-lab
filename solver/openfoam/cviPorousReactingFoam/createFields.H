IOdictionary cviProperties
(
    IOobject
    (
        "cviProperties",
        runTime.constant(),
        mesh,
        IOobject::MUST_READ,
        IOobject::NO_WRITE
    )
);

const scalar totalHours = cviProperties.getOrDefault<scalar>("totalHours", 100.0);
const scalar maxDeltaEps = cviProperties.getOrDefault<scalar>("maxDeltaPorosity", 0.04);
const scalar initialDensity = cviProperties.getOrDefault<scalar>("initialDensity", 200.0);
const scalar fiberDensity = cviProperties.getOrDefault<scalar>("fiberDensity", 1800.0);
const scalar pyrocarbonDensity = cviProperties.getOrDefault<scalar>("pyrocarbonDensity", 2100.0);
const scalar fiberRadius = cviProperties.getOrDefault<scalar>("fiberRadiusM", 4.5e-6);
const scalar kineticScale = cviProperties.getOrDefault<scalar>("kineticScale", 1.0);
const scalar forchheimerBeta = cviProperties.getOrDefault<scalar>("forchheimerBeta", 0.0);
const word precursorName = cviProperties.getOrDefault<word>("precursor", "CH4");
const fileName mechanismYaml = cviProperties.getOrDefault<fileName>("mechanismYaml", "");
const word fiberOrientation = cviProperties.getOrDefault<word>("fiberOrientation", "isotropic");
const scalar permRadial = cviProperties.getOrDefault<scalar>("permeabilityRadial", 1.0);
const scalar permAxial = cviProperties.getOrDefault<scalar>("permeabilityAxial", 1.0);
const scalar diffRadial = cviProperties.getOrDefault<scalar>("diffusivityRadial", 1.0);
const scalar diffAxial = cviProperties.getOrDefault<scalar>("diffusivityAxial", 1.0);
const bool radiationEnabled = cviProperties.getOrDefault<bool>("radiationEnabled", true);

volScalarField p
(
    IOobject("p", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volVectorField U
(
    IOobject("U", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volScalarField T
(
    IOobject("T", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volScalarField porosity
(
    IOobject("porosity", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volScalarField rhoFelt
(
    IOobject("rhoFelt", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volScalarField isPorous
(
    IOobject("isPorous", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::NO_WRITE),
    mesh,
    dimensionedScalar("zero", dimless, 0.0)
);

volScalarField Qem
(
    IOobject("Qem", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("zero", dimPower/dimVolume, 0.0)
);

volScalarField sootRisk
(
    IOobject("sootRisk", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("zero", dimless, 0.0)
);

volScalarField cPrecursor(IOobject("CH4", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE), mesh);
volScalarField cC2H4(IOobject("C2H4", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE), mesh);
volScalarField cC2H2(IOobject("C2H2", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE), mesh);
volScalarField cPAH(IOobject("C6H6", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE), mesh);
volScalarField cH2(IOobject("H2", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE), mesh);

volSymmTensorField kappaInv
(
    IOobject("kappaInv", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    mesh,
    dimensionedSymmTensor("zero", inv(dimArea), symmTensor::zero)
);

volScalarField dEffField
(
    IOobject("dEffField", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("D0", dimArea/dimTime, 2.0e-4)
);

volScalarField depRate
(
    IOobject("depRate", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("zero", dimDensity/dimTime, 0.0)
);

// Mark porous cellZone cells
const label porousZoneID = mesh.cellZones().findZoneID("porousFelt");
if (porousZoneID >= 0)
{
    const labelList& cells = mesh.cellZones()[porousZoneID];
    forAll(cells, i)
    {
        isPorous[cells[i]] = 1.0;
    }
}

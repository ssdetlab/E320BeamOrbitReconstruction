import sys
import numpy as np
import numpy.typing as npt
from pathlib import Path

project_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(project_dir / "Io"))
sys.path.insert(0, str(project_dir / "Geometry"))
sys.path.insert(0, str(project_dir / "Beamline"))

import ROOT
from Io.E320RootDataReader import E320RootDataReader
from Io.RootOrbitFitWriter import RootOrbitFitWriter

ROOT.gSystem.Load("/home/romanurmanov/work/E320/E320Prototype/E320Prototype_preprocessing/build/libDetEventClusteredDict.so")

# --------------------------------------------------------------
# Average orbit of a reference run as the orbit measurement of a target run
# with the same transport configuration (e.g. a dark current run, no beam
# to reconstruct).
#
# The fitted orbit file of the reference run (BeamTrackingRun) is averaged
# over the selected entries k = 1..n. The target run gets a fitted orbit file
# of the same structure with one entry per trigger, all with the averaged
# orbit, and the meta data (event id, trigger number, run number, quadrupole
# gradients) of the target run.
#
# With v_k the reconstructed (local x, local y, phi, theta) orbit at the
# reference and C_k its fit covariance (referenceCov), the orbit of a shot
# of another run is estimated by the mean <v>. Its error <v> - v_true has the
# covariance
#     C = J + (J + <C>) / n,
# J the shot to shot covariance of the true orbit, <C> the mean fit covariance.
# The sample covariance of the reconstructed orbits estimates J + <C>,
#     V = sum_k (v_k - <v>)(v_k - <v>)^T / (n - 1),
# so the referenceCov of the averaged entries is
#     C = (V - <C>)_+ + V / n,
# (.)_+ clipped to positive semi-definite. Every other branch is the
# element-wise mean over the selected entries.

# --------------------------------------------------------------
# Branches of the fitted orbit file (RootOrbitFitWriter) averaged
# element-wise: (branch name, writer member, kind)
averagedBranches = [
    ("bpmHitsGlobal", "bpmHitsGlobal", "vec3s"),
    ("bpmHitsLocal", "bpmHitsLocal", "vec2s"),
    ("beamHitsCov", "beamHitCovs", "mats"),
    ("beamHitsGlobalEst", "beamHitsGlobalEst", "vec3s"),
    ("beamHitsLocalEst", "beamHitsLocalEst", "vec2s"),
    ("residualsEst", "residualsEst", "vec2s"),
    ("pullsEst", "pullsEst", "vec2s"),
    ("referencePositionEst", "referencePositionEst", "vec3"),
    ("referenceMomentumEst", "referenceMomentumEst", "lorentz"),
    ("referenceCov", "referenceCov", "mat"),
    ("referenceBeamBunchCov", "referenceBeamBunchCov", "mat"),
    ("referenceAlignmentCov", "referenceAlignmentCov", "mat"),
    ("referenceGradientSystematicCov", "referenceGradientSystematicCov", "mat"),
    ("referenceAlignmentSampleShifts", "referenceAlignmentSampleShifts", "vecDs"),
    ("referenceAlignmentSampleCov", "referenceAlignmentSampleCov", "mat"),
    ("referenceFitChi2Est", "referenceFitChi2Est", "double"),
    ("referenceFitBootstrapPullsEst", "referenceFitBootstrapPullsEst", "vecD"),
    ("referenceFitBootstrapChi2Est", "referenceFitBootstrapChi2Est", "double"),
    ("referenceAlignmentSamplePullsEst", "referenceAlignmentSamplePullsEst", "vecDs"),
    ("referenceAlignmentSampleChi2Est", "referenceAlignmentSampleChi2Est", "doubles"),
    ("referenceAlignmentSampleCovPullsEst", "referenceAlignmentSampleCovPullsEst", "vecDs"),
    ("referencePositionPullsEst", "referencePositionPullsEst", "vec3"),
    ("referenceAnglePullsEst", "referenceAnglePullsEst", "vec2"),
]

# Branches copied from the reference run (identical in all entries)
copiedBranches = ["geometryIds"]

# Branches with the meta data of the target run
metadataBranches = ["eventId", "trgN", "runNumber", "quad1Grad", "quad2Grad", "quad3Grad"]

# --------------------------------------------------------------
class ReferenceOrbitSelector:
    """
    Selection of the reference run entries entering the average
    """
    class Config:
        """
        Nested configuration struct
        """
        # Maximal chi2 of the BPM residuals of both planes
        # (referenceFitChi2Est, ndf 4), np.inf -> no cut
        maxFitChi2 = np.inf

    def __init__(self, cfg: Config) -> None:
        """
        Constructor

        cfg: configuration
        """
        self.cfg = cfg

        # Names of the cuts, in the order they are applied
        self.cutNames = ["fitChi2"]

    def passFitChi2Cut(self, tree) -> bool:
        """
        Cut on the chi2 of the BPM residuals of both planes

        tree: reference tree at the current entry

        return: True if the entry passes the cut
        """
        return tree.referenceFitChi2Est <= self.cfg.maxFitChi2

    def getFailedCut(self, tree) -> str:
        """
        First cut the current entry fails

        tree: reference tree at the current entry

        return: name of the failed cut, empty if the entry passes all cuts
        """
        if (not self.passFitChi2Cut(tree)):
            return "fitChi2"
        return ""

# --------------------------------------------------------------
def toArray(obj, kind: str) -> npt.NDArray[np.float64]:
    """
    Values of a branch of the fitted orbit file

    obj: branch object of the current entry
    kind: branch kind (see averagedBranches)

    return: values of the branch
    """
    if (kind == "double"):
        return np.array(float(obj), dtype=np.float64)
    elif (kind == "doubles"):
        return np.array([float(val) for val in obj], dtype=np.float64)
    elif (kind == "vec2"):
        return np.array([obj.X(), obj.Y()], dtype=np.float64)
    elif (kind == "vec3"):
        return np.array([obj.X(), obj.Y(), obj.Z()], dtype=np.float64)
    elif (kind == "lorentz"):
        return np.array([obj.Px(), obj.Py(), obj.Pz(), obj.E()], dtype=np.float64)
    elif (kind == "vecD"):
        return np.array([obj[i] for i in range(obj.GetNrows())], dtype=np.float64)
    elif (kind == "mat"):
        return np.array([[obj[i][j] for j in range(obj.GetNcols())] for i in range(obj.GetNrows())], dtype=np.float64)
    elif (kind == "vec2s" or kind == "vec3s" or kind == "vecDs" or kind == "mats"):
        elementKind = {"vec2s": "vec2", "vec3s": "vec3", "vecDs": "vecD", "mats": "mat"}[kind]
        return np.array([toArray(element, elementKind) for element in obj], dtype=np.float64)
    raise RuntimeError(f"Unknown branch kind {kind}")

def setMember(member, kind: str, values: npt.NDArray[np.float64]) -> None:
    """
    Set a branch member of the writer

    member: writer member of the branch
    kind: branch kind (see averagedBranches)
    values: values of the branch
    """
    if (kind == "double"):
        member.value = float(values)
    elif (kind == "doubles"):
        member.clear()
        for val in values:
            member.push_back(float(val))
    elif (kind == "vec2"):
        member.Set(values[0], values[1])
    elif (kind == "vec3"):
        member.SetXYZ(values[0], values[1], values[2])
    elif (kind == "lorentz"):
        member.SetPxPyPzE(values[0], values[1], values[2], values[3])
    elif (kind == "vecD"):
        for i in range(len(values)):
            member[i] = values[i]
    elif (kind == "mat"):
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                member[i][j] = values[i, j]
    elif (kind == "vec2s"):
        member.clear()
        for vals in values:
            member.push_back(ROOT.TVector2(vals[0], vals[1]))
    elif (kind == "vec3s"):
        member.clear()
        for vals in values:
            member.push_back(ROOT.TVector3(vals[0], vals[1], vals[2]))
    elif (kind == "vecDs"):
        member.clear()
        for vals in values:
            vector = ROOT.TVectorD(len(vals))
            setMember(vector, "vecD", vals)
            member.push_back(vector)
    elif (kind == "mats"):
        member.clear()
        for vals in values:
            matrix = ROOT.TMatrixD(vals.shape[0], vals.shape[1])
            setMember(matrix, "mat", vals)
            member.push_back(matrix)
    else:
        raise RuntimeError(f"Unknown branch kind {kind}")

def getReferenceOrbitLocal(
        position: npt.NDArray[np.float64],
        momentum: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """
    Orbit at the reference in the local frame of the reference plane
    from the global position and momentum written by RootOrbitFitWriter:
    position (z, y, -x), momentum (p_z, p_y, -p_x), local frame
    (local x, local y, phi, theta) = (y, x, y', x')

    position: referencePositionEst (X, Y, Z) [mm]
    momentum: referenceMomentumEst (Px, Py, Pz, E) [GeV]

    return: (local x, local y, phi, theta) [mm, rad]
    """
    return np.array([
        position[1],
        -position[2],
        np.arctan2(momentum[1], momentum[0]),
        np.arctan2(-momentum[2], momentum[0])], dtype=np.float64)

# --------------------------------------------------------------
def averageReferenceRun(
        pathToReferenceFile: str,
        referenceTreeName: str,
        selector: ReferenceOrbitSelector) -> dict:
    """
    Average orbit of the reference run

    pathToReferenceFile: fitted orbit file of the reference run
    referenceTreeName: name of the fitted orbit tree
    selector: selection of the entries entering the average

    return: dict with the averaged branches (output units of the writer),
        the copied branches and the selection summary
    """
    referenceFile = ROOT.TFile(pathToReferenceFile)
    referenceTree = referenceFile.Get(referenceTreeName)
    if (not referenceTree):
        raise RuntimeError(f"No tree {referenceTreeName} in {pathToReferenceFile}")

    # Every branch of the reference file has to be handled
    branchNames = [branch.GetName() for branch in referenceTree.GetListOfBranches()]
    handledNames = [name for name, _, _ in averagedBranches] + copiedBranches + metadataBranches
    unhandledNames = [name for name in branchNames if name not in handledNames]
    missingNames = [name for name in handledNames if name not in branchNames]
    if (len(unhandledNames) > 0 or len(missingNames) > 0):
        raise RuntimeError(f"Branches of {pathToReferenceFile} not handled: {unhandledNames}, missing: {missingNames}")

    nEntries = referenceTree.GetEntries()
    nFailed = {name: 0 for name in selector.cutNames}

    sums = {}
    copied = {}
    orbits = []
    for idx in range(nEntries):
        referenceTree.GetEntry(idx)

        failedCut = selector.getFailedCut(referenceTree)
        if (failedCut != ""):
            nFailed[failedCut] += 1
            continue

        for name, _, kind in averagedBranches:
            values = toArray(getattr(referenceTree, name), kind)
            if (name not in sums):
                sums[name] = np.zeros(shape=values.shape, dtype=np.float64)
            if (values.shape != sums[name].shape):
                raise RuntimeError(f"Entry {idx}: branch {name} has shape {values.shape}, expected {sums[name].shape}")
            sums[name] += values

        for name in copiedBranches:
            values = [int(val) for val in getattr(referenceTree, name)]
            if (name not in copied):
                copied[name] = values
            if (values != copied[name]):
                raise RuntimeError(f"Entry {idx}: branch {name} differs from the first selected entry")

        orbits.append(getReferenceOrbitLocal(
            toArray(referenceTree.referencePositionEst, "vec3"),
            toArray(referenceTree.referenceMomentumEst, "lorentz")))

    nSelected = len(orbits)
    print(f"Reference run: {nEntries} entries, {nSelected} selected")
    for name in selector.cutNames:
        print(f"    failed {name} cut: {nFailed[name]}")
    if (nSelected < 2):
        raise RuntimeError("Less than 2 selected reference entries")

    averages = {name: sums[name] / nSelected for name in sums}

    # Covariance of the averaged orbit as the orbit of a shot of another run
    orbits = np.array(orbits)
    orbitSampleCov = np.cov(orbits, rowvar=False)
    fitCov = averages["referenceCov"]

    eigVals, eigVecs = np.linalg.eigh(orbitSampleCov - fitCov)
    jitterCov = eigVecs @ np.diag(np.clip(eigVals, 0, None)) @ eigVecs.T

    averages["referenceCov"] = jitterCov + orbitSampleCov / nSelected

    print(f"Mean orbit at the reference (local x, local y, phi, theta) [mm, mrad]: "
          f"{np.mean(orbits, axis=0) * np.array([1, 1, 1e3, 1e3])}")
    toMicro = np.array([1e3, 1e3, 1e6, 1e6], dtype=np.float64)
    print(f"Orbit sample sqrt diag [um, urad]: {np.sqrt(np.diagonal(orbitSampleCov)) * toMicro}")
    print(f"Mean fit sqrt diag [um, urad]: {np.sqrt(np.diagonal(fitCov)) * toMicro}")
    print(f"Shot to shot sqrt diag [um, urad]: {np.sqrt(np.diagonal(jitterCov)) * toMicro}"
          f"{' (clipped)' if np.any(eigVals < 0) else ''}")
    print(f"Averaged orbit sqrt diag [um, urad]: {np.sqrt(np.diagonal(averages['referenceCov'])) * toMicro}")

    return {
        "averages": averages,
        "copied": copied,
        "nEntries": nEntries,
        "nSelected": nSelected,
        "nFailed": nFailed}

# --------------------------------------------------------------
def processRun(
        pathToReferenceFile: str,
        referenceTreeName: str,
        selector: ReferenceOrbitSelector,
        pathToDataDir: str,
        runPrefix: str,
        dataTreeName: str,
        dataEventKey: str,
        outDirPath: str,
        outTreeName: str) -> None:
    referenceRun = averageReferenceRun(pathToReferenceFile, referenceTreeName, selector)

    # ------------------------------------------------------
    dataPathList = Path(pathToDataDir).rglob('*.root')
    dataPaths = [str(path) for path in dataPathList]
    dataPaths.sort()
    for path in dataPaths:
        print(path)

    dataReaderCfg = E320RootDataReader.Config()
    dataReaderCfg.treeName = dataTreeName
    dataReaderCfg.filePaths = dataPaths
    dataReaderCfg.eventKey = dataEventKey

    dataReader = E320RootDataReader(dataReaderCfg)

    # ------------------------------------------------------
    outDir = Path(outDirPath + "/" + runPrefix)
    outDir.mkdir(exist_ok = True)
    print(f"Output directory: {outDir}")

    beamWriterCfg = RootOrbitFitWriter.Config()
    beamWriterCfg.filePath = str(outDir) + "/fitted-beam-" + runPrefix + ".root"
    beamWriterCfg.treeName = outTreeName

    beamWriter = RootOrbitFitWriter(beamWriterCfg)

    # Averaged orbit, identical in all entries
    for name, member, kind in averagedBranches:
        setMember(getattr(beamWriter, member), kind, referenceRun["averages"][name])
    for name in copiedBranches:
        getattr(beamWriter, name).clear()
        for val in referenceRun["copied"][name]:
            getattr(beamWriter, name).push_back(val)

    # Meta data of the target run
    nEntries = dataReader.getNEntries()
    for idx in range(nEntries):
        trgN, runNumber, magnets = dataReader.readMetadata()

        beamWriter.eventId.value = idx
        beamWriter.trgN.value = trgN
        beamWriter.runNumber.value = runNumber
        beamWriter.quad1Grad.value = magnets[0]
        beamWriter.quad2Grad.value = magnets[1]
        beamWriter.quad3Grad.value = magnets[2]

        beamWriter.tree.Fill()

        if (idx % 100 == 0):
            print(f"{idx}/{nEntries}")

if __name__ == "__main__":
    # Fitted orbit file of the reference run (BeamTrackingRun output)
    pathToReferenceFile = ("/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/"
                           "out_data/data/global_2026_data/data/data_Run0/fitted-beam-data_Run0.root")

    selectorCfg = ReferenceOrbitSelector.Config()
    selectorCfg.maxFitChi2 = 20

    selector = ReferenceOrbitSelector(selectorCfg)

    # Runs without beam getting the averaged orbit of the reference run
    pathToDataDir = "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_dataInRootFormat/local_alignment_data/raw/dark"

    outDirPath = "/home/romanurmanov/work/E320/E320Prototype/E320Prototype_bpm_analysis/out_data/data/global_2026_data/data"

    runDirsList = Path(pathToDataDir).rglob('data_Run*')
    for path in runDirsList:
        print(path)
        strPath = str(path)

        startIdx = strPath.find("data_Run")
        runPrefix = strPath[startIdx:]
        print(runPrefix)

        strPath = strPath + "/ev_data"
        processRun(pathToReferenceFile = pathToReferenceFile,
                   referenceTreeName = "fitted-beam",
                   selector = selector,
                   pathToDataDir = strPath,
                   runPrefix = runPrefix,
                   dataTreeName = "MyTree",
                   dataEventKey = "event",
                   outDirPath = outDirPath,
                   outTreeName = "fitted-beam")

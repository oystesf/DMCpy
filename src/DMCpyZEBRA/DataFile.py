# SPDX-License-Identifier: MPL-2.0
import h5py as hdf
import datetime
from h5py._hl import attrs
import numpy as np
import pickle as pickle
import matplotlib.pyplot as plt
import pandas as pd
import DMCpyZEBRA as DMCpy
from DMCpyZEBRA import InteractiveViewer
from DMCpyZEBRA.TasUBlibDEG import converterToA3A4Z,calculateBMatrix,calcCell
import os

import warnings

import copy
import zlib
from concurrent.futures import ThreadPoolExecutor
from DMCpyZEBRA._tools import KwargChecker, MPLKwargs, roundPower,calculateRotationMatrixAndOffset2
from DMCpyZEBRA import Sample, flatPanel, zebraLoader, zebraUB
from DMCpyZEBRA.FileStructure import HDFCounts, HDFCountsBG, HDFTranslation, HDFTranslationAlternatives, HDFTranslationDefault, HDFTranslationFunctions
from DMCpyZEBRA.FileStructure import HDFInstrumentTranslation, HDFInstrumentTranslationFunctions, extraAttributes, possibleAttributes 
from DMCpyZEBRA.FileStructure import HDFTypes, HDFUnits, shallowRead, checkSteps



scanTypes = ['Old Data','Powder','A3']

def decode(item):
    """Test and decode item to utf8"""
    if hasattr(item,'__len__') and np.ndim(item)>0: # a 0-d array has __len__ and no length
        if len(item)>0:
            if hasattr(item[0],'decode'):
                item = item[0].decode('utf8')
            
                    
    return item


@KwargChecker()
def maskFunction(phi,maxAngle=10.0):
    """Mask all phi angles outside plus/minus maxAngle

    Args:

        - phi (array): Numpy array of phi angles to be masked

    Kwargs:

        - maxAngle (float): Mask points greater than this or less than -maxAngle in degrees (default 10)
    """
    return np.abs(phi)>maxAngle

@KwargChecker()
def findCalibration(fileName):
    """Find detector calibration for specified file

    Args:

        - fileName (str): Name of file for which calibration is needed

    Returns:

        - calibration (array): Detector efficiency

        - calibrationName (str): Name of calibration file used

    Raises:

        - fileNotFoundError

    """

    # Extract only actual file name if path is provided    
    fileName = os.path.split(fileName)[-1]

    # Split name in 'dmcyyyynxxxxxx.hdf'
    year,fileNo = [int(x) for x in fileName[3:].replace('.hdf','').split('n')]

    calibrationDict = DMCpy.calibrationDict

    # Calibration files do not cover the wanted year
    if not year in calibrationDict.keys():
        warnings.warn('Calibration files for year {} (extracted from file name "{}") is'.format(year,fileName)+\
            ' not covered in calibration tables. Please update to newest version by invoking "pip install --upgrade DMCpy"')
        calibration = np.ones((128,1152))
        calibrationName = 'None'
        return calibration,calibrationName
        #raise FileNotFoundError('Calibration files for year {} (extracted from file name "{}") is'.format(year,fileName)+\
        #    ' not covered in calibration tables. Please update to newest version by invoking "pip install --upgrade DMCpy"')

    yearCalib = calibrationDict[year]
    
    limits = yearCalib['limits']
    
    # Calibration name is index of the last limit below file number
    idx = np.sum([fileNo>limits])-1
    
    idx = np.max([idx,0]) # ensure that idx is not negative
    
    # Calibration is saved in yearCalib with name of calibration file
    calibrationName = yearCalib['names'][idx]
    calibration = yearCalib[calibrationName]
    return calibration,calibrationName

def readCounts(filePath,workers=8):
    """The detector counts of a file. Reading them is decompressing them --
    gzip, one chunk per scan step, on one thread in h5py -- so the chunks are
    read as they are and decompressed on several threads (zlib releases the
    GIL). A file that is not stored that way is read the plain way."""
    with hdf.File(filePath,mode='r') as f:
        dataset = f.get(HDFCounts)
        plain = dataset.chunks is None or dataset.compression != 'gzip' or dataset.shuffle \
            or dataset.fletcher32 or dataset.scaleoffset is not None or dataset.ndim != 3 \
            or tuple(dataset.chunks[1:]) != tuple(dataset.shape[1:]) or dataset.chunks[0] != 1 \
            or dataset.dtype.byteorder not in ('=','|','<' if np.little_endian else '>')
        if plain:
            return np.array(dataset)
        out = np.empty(dataset.shape,dataset.dtype)
        try:
            chunks = [dataset.id.read_direct_chunk((i,0,0)) for i in range(dataset.shape[0])]
        except Exception:
            return np.array(dataset)
        # a chunk written with a filter skipped is not gzip: leave those files to h5py
        if any(filterMask != 0 for filterMask,_data in chunks):
            return np.array(dataset)
        packed = [data for _filterMask,data in chunks]

    def unpack(i):
        out[i] = np.frombuffer(zlib.decompress(packed[i]),dtype=out.dtype).reshape(out.shape[1:])
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(unpack,range(len(packed))))
    return out


def readItem(f,key):
    """The value at a key, in a list also if it is stored without one; an empty array of no dimension if it is not there."""
    item = f.get(key) if key else None
    value = np.array(item)
    return value.reshape(1) if item is not None and value.shape == () else value

#: what the pixels or the rotations were made from: set afterwards it would change nothing in Q
FIXED = ('nu','radius','pixelSize','pixelOffset','chi','phiRaw','instrGeometry')

def _bMatrix(cell):
    return calculateBMatrix(calcCell(np.asarray(cell,dtype=float)))

def fileIdentity(filePath):
    """What tells whether a file has changed."""
    stat = os.stat(filePath)
    return stat.st_size,stat.st_mtime_ns

def difference(counts,background):
    """Counts minus a background, which may go below zero."""
    if counts.dtype.kind in 'ui' and background.dtype.kind in 'ui':
        largest = max(int(np.max(counts,initial=0)),int(np.max(background,initial=0)))
        kind = np.int32 if largest < 2**30 else np.int64
        return counts.astype(kind)-background.astype(kind)
    return counts.astype(np.float32)-background

# Custom class designed to perform a lazy q calculation. Usage:
# All calculations are needed: q[None]
# Only a specific slice is needed: q[:10]
class lazyQ(object):
    def __init__(self,rotationMatrix,q_temp):
        self.rotationMatrix = rotationMatrix
        self.q_temp = q_temp
        
    def __getitem__(self,sl=None):
        return np.einsum('jki,k...->ji...',self.rotationMatrix[:,:,sl].reshape(3,3,-1),self.q_temp)




def getNX_class(x,y,attribute):
    try:
        variableType = y.attrs['NX_class']
    except:
        variableType = ''
    if variableType==attribute:
        return x

def getInstrument(file):
    location = file.visititems(lambda x,y: getNX_class(x,y,b'NXinstrument'))
    return file.get(location)

noMonochromator = 'a beam that follows the sample needs the distance of the monochromator, which is not known (2.82 m is that of DMC)'

#: Distance between two rows of the detector (m): the pitch of its read-out strips
STRIP_PITCH = 1.6e-3


@KwargChecker(include=['radius','twoTheta','verticalPosition','twoThetaPosition','forcePowder','sampleOffsetZ','beamFollowsSample','useBadFrames','edges','panelCalibration']+list(HDFTranslation.keys()))
def loadDataFile(fileLocation=None,fileType='Unknown',unitCell=None,forcePowder=False,**kwargs):
    """Load a ZEBRA area-detector scan.

    Frames with a wrong angle or a monitor that cannot be divided by, and the edge of the panel, are masked. What is wrong
    with the frames is warned of and kept in `remark`.

    Kwargs:

        - useBadFrames (bool): use also the frames with a wrong angle, and scans whose frames cannot be judged; never the
          frames with a monitor that cannot be divided by (default False)

        - edges (bool): mask the pixels outside the lit area of the panel (default True)

        - panelCalibration (dict): distance (mm), gamma0, nu0 (degrees), centre (column, row) for those of the file, each
          only if given; provisional, and said so in `status` (default flatPanel.CALIBRATION, empty: the file's)

        - unitCell (list): the cell to use instead of that of the file. The UB of the file is taken over to it, as
          when the cell of the sample is set, if it is within 5 % and 3 degrees (default None)

        - UB (array): the UB to use instead of that of the file, without 2 pi as in the file; with unitCell it is the
          UB of that cell (default None)

    """
    if fileLocation is None:
        return DataFile()

    if isinstance(fileLocation,(DataFile)):
        if fileLocation.fileType.lower() == 'powder':
            return PowderDataFile(fileLocation,unitCell=unitCell)
        elif fileLocation.fileType.lower() == 'singlecrystal':
            return SingleCrystalDataFile(fileLocation,unitCell=unitCell)
        else:
            return DataFile(fileLocation,unitCell=unitCell)
    elif not os.path.exists(fileLocation): # load file from disk
        raise FileNotFoundError('Provided file path "{}" not found.'.format(fileLocation))

    with hdf.File(fileLocation,mode='r') as f:
        if not 'entry1/ZEBRA' in f:
            raise ValueError('{} is not a ZEBRA file, and this package reads no other'.format(fileLocation))
    if forcePowder or fileType.lower() == 'powder':
        raise ValueError('A ZEBRA file is a scan of a single crystal and cannot be read as a powder file')
    for key in ['twoTheta','verticalPosition']:
        if key in kwargs:
            raise ValueError('The pixels of a ZEBRA file come from its header, {} cannot be given'.format(key))
    if kwargs.get('beamFollowsSample'):
        raise ValueError('ZEBRA: '+noMonochromator)

    useBadFrames,edges = kwargs.pop('useBadFrames',False),kwargs.pop('edges',True)
    calibration = kwargs.pop('panelCalibration',None)
    givenUB = kwargs.pop('UB',None)

    # the header, checked; what it says about the detector is the geometry
    scan = zebraLoader.load(fileLocation)
    if zebraLoader.normalBeamProblem(scan):
        raise ValueError('{}: {}'.format(os.path.basename(fileLocation),zebraLoader.normalBeamProblem(scan)))
    usable = np.ones(scan.frames,dtype=bool)
    usable[scan.badMonitor] = False
    good = usable if useBadFrames else scan.good
    if not good.any():
        raise ValueError('{}: no frame of this scan can be used ({}); {}'.format(os.path.basename(fileLocation),scan.report(),
            'useBadFrames=True uses all with a monitor' if usable.any() else 'no monitor can be divided by'))
    df = SingleCrystalDataFile(fileLocation)

    df.instrGeometry,df.wavelength = scan.mode,scan.wavelength
    # Insert standard values if not present in kwargs
    if 'sampleOffsetZ' in kwargs:
        temp_sampleOffsetZ = kwargs['sampleOffsetZ']
        del kwargs['sampleOffsetZ']
    else:
        temp_sampleOffsetZ = None
    # which beam model a sample height is turned into Q with: before the height is set
    if 'beamFollowsSample' in kwargs:
        df.beamFollowsSample = bool(kwargs['beamFollowsSample'])
        del kwargs['beamFollowsSample']

    # ZEBRA-only handling: the panel as the file has it, or as a calibration set by hand has it; panelGeometry keeps both
    used,df.panelGeometry = flatPanel.calibrated(scan,calibration)
    df.radius = used['distance']/1000.0 # distance of the panel, converted from mm to m
    df.nu = used['nu']
    df.twoThetaPosition = used['gamma']
    df.pixelSize = tuple(size/1000.0 for size in scan.pixelSize) # column, row
    df.pixelOffset = used['centre']

    # one value per frame, also of what does not move, and of a scan that was stopped
    df.A3,df.phiRaw,df.chi = -scan.omega,np.array(scan.phi),np.array(scan.chi)
    df.monitor,df.time = np.array(scan.monitor),np.array(scan.time)
    # the temperature log without the zeros NICOS writes before what this scan measured (a series takes its mean)
    log = np.ravel(np.asarray(df.temperature,dtype=float))
    df.temperature = log[np.isfinite(log) & (log > 0)] if np.any(np.isfinite(log) & (log > 0)) else np.array([np.nan])
    df.frameMask = ~good
    df.fileFrameMask = ~good
    df.scanAxis = scan.axis
    df.useBadFrames = bool(useBadFrames)
    df.edgeMask = flatPanel.edgeMask(df.countShape[1:]) if edges else np.zeros(df.countShape[1:],dtype=bool)
    df.remark = scan.report()
    df.status = flatPanel.status(flatPanel.note([df.panelGeometry]))
    df._fileIdentity = fileIdentity(fileLocation)

    # The cell and the UB that are given, or those of the file. A UB that cannot be used never becomes that of the
    # sample: it has the B of its cell then, and nothing is cut in hkl until one is put on it
    df.fileUB,df.fileCell = 2*np.pi*np.array(scan.UB),np.array(scan.cell)
    cell = np.array(scan.cell if unitCell is None else unitCell,dtype=float).ravel()
    UB = np.array(scan.UB if givenUB is None else givenUB,dtype=float).reshape(3,3)
    df.UB = UB
    impossible = zebraLoader.cellProblem(cell)
    problem = 'the cell cannot be a crystal ({})'.format(impossible) if impossible else zebraUB.problem(UB,cell)
    if givenUB is not None and problem and not impossible and not zebraUB.problem(UB/(2*np.pi),cell):
        raise ValueError('UB= is taken without 2 pi, as the file has it: this one fits the cell only after dividing by 2 pi')
    if unitCell is not None and givenUB is None and not problem and not zebraLoader.cellProblem(scan.cell):
        UB = UB @ np.linalg.inv(_bMatrix(scan.cell)) @ _bMatrix(cell) # the orientation of the file, with the lengths of the given cell
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Updating UB matrix with B',category=UserWarning)
        df.sample.unitCell = np.array([1.0,1.0,1.0,90.0,90.0,90.0]) if impossible else cell
    df.sample.UB = np.array(df.sample.B) if problem else 2*np.pi*UB
    df.sample.getProjectionVectorsFromUB()
    df.sample.projectionOfLoading = df.sample.projectionVectors      # set by nobody: the GUI's projectionInUse leaves it out
    df.sample.problem = problem

    # Overwrite parameters provided in the kwargs
    for key,item in kwargs.items():
        setattr(df,key,item)

    
    if temp_sampleOffsetZ is None:
        df.initializeQ()
        
    else:
        df.sampleOffsetZ = temp_sampleOffsetZ
    # A pixel with no efficiency has no intensity, only a division by zero.
    # (The normalization of a powder file has a leading axis of one, that of
    # a single-crystal file has none.)
    df.loadNormalization()
    warnings.warn('{}: {}'.format(os.path.basename(fileLocation),df.status),flatPanel.UnverifiedGeometry,stacklevel=3)
    dead = np.asarray(df.normalization)<=0
    if dead.size == int(np.prod(df.mask.shape[1:])):
        df.mask[:,dead.reshape(df.mask.shape[1:])] = True

    df._loaded = True
    return df



class DataFile(object):
    def __setattr__(self,name,value):
        if name in FIXED and self.__dict__.get('_loaded',False):
            raise AttributeError('{} cannot be set after loading: Q was worked out with it and would not change'.format(name))
        object.__setattr__(self,name,value)

    _backgroundScale = None # factor of the background for every step
    _backgroundVariance = 0.0 # variance of the background, before it is scaled, over the background
    _variance = None # of a scan that was summed to a powder file
    @KwargChecker()
    def __init__(self, file=None,unitCell=None,forcePowder=False):
        self.fileType = 'DataFile'
        self._twoThetaOffset = 0.0
        self.monochromatorDistance = 2.82 # <----------------- CHECK
        self._counts = None
        self._background = None
        self._variance = None
        self._backgroundVariance = None

        if not file is None: 
            if isinstance(file,DataFile): # Copy everything from provided file
                # Copy all file settings
                self.updateProperty(file.__dict__)

            elif os.path.exists(file): # load file from disk
                self.loadFile(file,unitCell=unitCell)


            else:
                raise FileNotFoundError('Provided file path "{}" not found.'.format(file))

    @KwargChecker()
    def loadFile(self,filePath,unitCell=None,forcePowder=False):
        if not os.path.exists(filePath):
            raise FileNotFoundError('Provided file path "{}" not found.'.format(filePath))

        self.folder, self.fileName = os.path.split(filePath)

        # setup standard parameters

        self._wavelength = 0.0


        # Open file in reading mode
        with hdf.File(filePath,mode='r') as f:
            self.instr = getInstrument(f).name.split('/')[-1]
            HDFTranslationInstr = HDFTranslation
            HDFTranslationAlternativesInstr = HDFTranslationAlternatives

            self.sample = Sample.Sample(sample=f.get(HDFTranslationInstr['sample']))
            self.countShape = f.get(HDFCounts).shape
            self.hasBackground = not f.get(HDFCountsBG) is None
            # load standard things using the shallow read

            if not f.get('/entry/reduction') is None: # Data file is a merged/reduced data file
                red = f['/entry/reduction']

                # Complicated way to avoid having to guess the name of the reduction algorithm.....
                self.original_files = np.asarray([name.decode('UTF8') for name in list(red.values())[0].get('rawdata')]) 
                
            for parameter in HDFTranslationInstr.keys():
                if parameter in ['unitCell','sample','unitCell']:
                    continue
                if parameter in HDFTranslationAlternativesInstr:
                    for entry in HDFTranslationAlternativesInstr[parameter]:
                        value = readItem(f,entry)
                        if not value.shape == ():
                            break

                elif parameter in HDFTranslationInstr:
                    value = readItem(f,HDFTranslationInstr[parameter])
                    TrF= HDFTranslationFunctions
                elif parameter in HDFInstrumentTranslation:
                    value = readItem(f,HDFInstrumentTranslation[parameter])
                    TrF= HDFInstrumentTranslationFunctions

                if value.shape == () or value is None:
                    value = HDFTranslationDefault[parameter]

                else:
                    for func,args in TrF[parameter]:
                        value = getattr(value,func)(*args)
                
                setattr(self,parameter,value)
                
                
        self.countShape = (1,*self.countShape) # Standard shape
        # the cell is set by loadDataFile, which knows whether it can be one
    
    def panel(self):
        """The detector as it stands: a flat panel that tilts with the arm (UNVERIFIED), lengths in metres."""
        return flatPanel.FlatPanel(self.twoThetaPosition,self.nu,self.radius,self.pixelSize,self.pixelOffset,
                                   shape=tuple(self.countShape[-2:]))

    def initializeQ(self):
        panel = self.panel()
        self.pixelPosition = panel.positions()
        gamma,self.nuPixel = panel.angles()
        # the sign of DMCpy: the in-plane angle of a pixel is minus gamma, and z is minus the vertical position
        self.twoTheta = -gamma
        self.verticalPosition = -self.pixelPosition[2,:,0]


        #self.Monitor = self.monitor
        
        self.alpha = self.nuPixel

        self.calculateQ()
        self.generateMask(maskingFunction=None)


    
    def loadNormalization(self):
        # Load calibration
        self.normalization = np.ones(self.countShape[1:],dtype=float)

    def __len__(self):
        if not hasattr(self,'countShape'):
            if hasattr(self,'counts'):
                self.countShape = self.counts.shape[0]
            else:
                return 0
        return self.countShape[0]

    @property
    def A3(self):
        return self.sample.rotation_angle

    @A3.getter
    def A3(self):
        if not hasattr(self.sample,'rotation_angle'):
            self.sample.rotation_angle = np.array([0.0]*len(self.monitor))
        return self.sample.rotation_angle
        

    @A3.setter
    def A3(self,A3):
        if A3 is None:
            self.sample.rotation_angle = np.array([0.0]*len(self.monitor))
        else:
            self.sample.rotation_angle = A3
        if hasattr(self,'ki'):
            self.calculateQ()
    

    @property
    def twoThetaPosition(self):
        return self._detector_position

    @twoThetaPosition.getter
    def twoThetaPosition(self):
        if not hasattr(self,'_detector_position'):
            self._detector_position = 0.0
        return self._detector_position+self.twoThetaOffset

    @twoThetaPosition.setter
    def twoThetaPosition(self,twoTheta):
        value = float('nan') if twoTheta is None else float(np.ravel(twoTheta)[0])
        self._detector_position = 0.0 if np.isnan(value) else value
        if hasattr(self,'pixelPosition'):
            self._rebuildGeometry()



    @property
    def Ki(self):
        return self._Ki

    @Ki.getter
    def Ki(self):
        return self._Ki

    @Ki.setter
    def Ki(self,Ki):
        self._Ki = Ki
        self.wavelength = np.full_like(self.wavelength,2*np.pi/Ki)
        self.calculateQ()

    @property
    def twoThetaOffset(self):
        return self._twoThetaOffset

    @twoThetaOffset.getter
    def twoThetaOffset(self):
        return self._twoThetaOffset

    @twoThetaOffset.setter
    def twoThetaOffset(self,dTheta):
        self._twoThetaOffset = float(dTheta)
        # The pixel positions have to be rebuilt for the offset to reach Q
        if hasattr(self,'pixelPosition'):
            self._rebuildGeometry()
        else:
            self.calculateQ()

    @property
    def wavelength(self):
        return self._wavelength

    @wavelength.getter
    def wavelength(self):
        if not hasattr(self,'_wavelength'):
            self._wavelength = 0.0
        return self._wavelength

    @wavelength.setter
    def wavelength(self,wavelength):
        self._wavelength = wavelength
        self._Ki = 2*np.pi/wavelength
        self.calculateQ()
    
    @property
    def sampleOffsetZ(self):
        return self._sampleOffsetZ

    @sampleOffsetZ.getter
    def sampleOffsetZ(self):
        if not hasattr(self,'_sampleOffsetZ'):
            self._sampleOffsetZ =  0.0
        return self._sampleOffsetZ

    @sampleOffsetZ.setter
    def sampleOffsetZ(self,sampleOffsetZ):
        self._sampleOffsetZ = sampleOffsetZ
        self._rebuildGeometry()

    def _rebuildGeometry(self):
        """Recompute pixel positions and Q after a geometry parameter changed,
        keeping the mask: initializeQ starts from an empty one."""
        mask = getattr(self,'mask',None) if hasattr(self,'pixelPosition') else None
        self.initializeQ()
        if mask is not None:
            self.mask = mask

    def calculateRotationMatrix(self):
        zero = np.zeros_like(self.A3)
        ones = np.ones_like(self.A3)
        omMat = np.array([[np.cos(np.deg2rad(self.A3)),np.sin(np.deg2rad(self.A3)),zero],
                          [-np.sin(np.deg2rad(self.A3)),np.cos(np.deg2rad(self.A3)),zero],
                          [zero,zero,ones]])
        if self.instrGeometry == 'nb':
            return omMat
        elif self.instrGeometry == 'bi':
            chiMat = np.array([[np.cos(np.deg2rad(self.chi)),zero,-np.sin(np.deg2rad(self.chi))],
                               [zero,ones,zero],
                               [np.sin(np.deg2rad(self.chi)),zero,np.cos(np.deg2rad(self.chi))]])
            phiMat = np.array([[np.cos(np.deg2rad(self.phiRaw)),-np.sin(np.deg2rad(self.phiRaw)),zero],
                               [np.sin(np.deg2rad(self.phiRaw)),np.cos(np.deg2rad(self.phiRaw)),zero],
                               [zero,zero,ones]])
            return np.einsum('ijm,jkm,klm->ilm', phiMat, chiMat, omMat) 
        raise AttributeError(f'Instr geometry {self.instrGeometry} not supported')

    def calculateQ(self):
        """Calculate Q and qx,qy,qz using the current A3 values"""
        if not (hasattr(self,'Ki') and hasattr(self,'twoTheta')
                and hasattr(self,'alpha') and hasattr(self,'A3')):
            return 

        # A sample at height sampleOffsetZ (metres, along +z) sees every pixel
        # from there, so the scattered direction is pixel - (0,0,offset). On
        # DMC the beam is focused on the centre of the goniometer and is not
        # tilted by the offset; with a flat monochromator it can follow the
        # sample, which beamFollowsSample = True switches on.
        if getattr(self,'beamFollowsSample',False):
            raise ValueError(noMonochromator)
        self.neu = 0.0
        self.ki = np.array([0.0,np.cos(np.deg2rad(self.neu)),np.sin(np.deg2rad(self.neu))])*self.Ki# along ki=2pi/lambda with y (Lumsden2005)
        self.ki.shape = (3,1,1)

        seenFromSample = self.pixelPosition-np.array([0.0,0.0,self.sampleOffsetZ]).reshape(3,1,1)
        self.kf = self.Ki*seenFromSample/np.linalg.norm(seenFromSample,axis=0)

        if self.fileType.lower() == 'singlecrystal': # A3 Scan
            # rotate kf to correct for A3
            self.rotMat = self.calculateRotationMatrix()

            self.q_temp = self.kf-self.ki

            self.q = lazyQ(self.rotMat, self.q_temp)

            # |Q| does not depend on A3: a view, not nSteps copies (339 MB a file)
            self.Q = np.broadcast_to(np.linalg.norm(self.q[0],axis=0),self.countShape)
        else:
            self.qLocal = self.ki-self.kf
            self.Q = np.array([np.linalg.norm(self.qLocal,axis=0)])

        #self.correctedTwoTheta = 2.0*np.rad2deg(np.arcsin(self.wavelength*self.Q[0]/(4*np.pi)))[np.newaxis].repeat(self.Q.shape[0],axis=0)
        

    def generateMask(self,maskingFunction = maskFunction, replace=True, **pars):
        """Generate mask to applied to data in data file
        
        Kwargs:

            - maskingFunction (function): Function called on self.phi to generate mask (default maskFunction)

            - replace (bool): If true new mask replaces old one, otherwise add together (default True)

        All other arguments are passed to the masking function.

        """

        # check if counts attribute is available

        covered = self._uncover()

        if len(self.countShape) <1:#not hasattr(self,'counts'):
            raise RuntimeError('DataFile does not contain any counts. Look for self.counts but found nothing.')

        if maskingFunction is None:
            if replace:
                self.mask = np.zeros(self.countShape,dtype=bool)
            else:
                self.mask += np.zeros(self.countShape,dtype=bool)
        else:
            if replace:
                self.mask = maskingFunction(self.phi,**pars).reshape(*self.countShape)
            else:
                self.mask += maskingFunction(self.phi,**pars).reshape(*self.countShape)
        # whatever the masking function says, the frames and pixels that cannot be used stay out
        if hasattr(self,'frameMask'):
            self.mask = self.mask | self.fileFrameMask[:,np.newaxis,np.newaxis] | self.edgeMask[np.newaxis]
            self._cover(covered)
        
        

    def _uncover(self):
        """Give the frames that were left out only because of a background the mask back that they had; returns which they
        were. A frame that is not all masked any more has got another mask since, which is kept."""
        covered = getattr(self,'_covered',{})
        if covered:
            self.mask = np.array(self.mask)
        for frame,mask in covered.items():
            if self.mask[frame].all():
                self.mask[frame] = mask
        self._covered = {}
        return list(covered)

    def _cover(self,frames):
        """Leave frames out, and keep the mask they had."""
        if len(frames):
            self.mask = np.array(self.mask)
        self._covered = {int(frame):np.array(self.mask[frame]) for frame in frames}
        for frame in frames:
            self.mask[frame] = True

    def _backgroundBad(self,badFrames):
        """The frames that are bad in the background are left out as long as it is the background."""
        bad = np.asarray(badFrames,dtype=bool)
        self._uncover()
        self.frameMask = self.fileFrameMask | bad
        self._cover(np.flatnonzero(bad & ~self.fileFrameMask))

    def updateProperty(self,dictionary):
        """Update self with key and values from provided dictionary. Overwrites any properties already present."""
        if isinstance(dictionary,dict):
            for key,item in dictionary.items():
                if key == 'exclude': continue
                if key == 'kwargs': # copy kwargs directly and continue
                    self.kwargs = item
                    continue
                item = decode(item)
                self.__setattr__(key,copy.deepcopy(item))
        else:
            raise AttributeError('Provided argument is not of type dictionary. Received instance of type {}'.format(type(dictionary)))


    @KwargChecker(function=plt.errorbar,include=MPLKwargs)
    def plotDetector(self,ax=None,applyCalibration=True,**kwargs):
        """Plot intensity as function of twoTheta (and vertical position of pixel in 2D)

        Kwargs:

            - ax (axis): Matplotlib axis into which data is plotted (default None - generates new)

            - applyCalibration (bool): If true, take detector efficiency into account (default True)

            - All other key word arguments are passed on to plotting routine

        """

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()

        
        checkSteps(self,self.counts,('monitor',)) # (A3 is not used)
        if applyCalibration:
            with np.errstate(divide='ignore',invalid='ignore'): # of frames that are masked below
                intensity=self.intensity/self.monitor.reshape(-1,1,1)#1.0/self.normalization

        with np.errstate(divide='ignore',invalid='ignore'):
            count_err = np.sqrt(np.abs(self.counts))
            intensity_err = count_err/self.monitor.reshape(-1,1,1)
        if applyCalibration:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                intensity_err*=1.0/self.normalization
 


        # If data is one dimensional
        if self.twoTheta.shape[1] == 1:
            if not 'fmt' in kwargs:
                kwargs['fmt'] = '_'

            ax._err = ax.errorbar(self.twoTheta[np.logical_not(self.mask)],intensity[np.logical_not(self.mask)],intensity_err[np.logical_not(self.mask)],**kwargs)
            ax.set_xlabel(r'$2\theta$ [deg]')
            ax.set_ylabel(r'Counts/mon [arb]')

            def format_coord(ax,xdata,ydata):
                if not hasattr(ax,'xfmt'):
                    ax.mean_x_power = roundPower(np.mean(np.diff(ax._err.get_children()[0].get_data()[0])))
                    ax.xfmt = r'$2\theta$ = {:3.'+str(ax.mean_x_power)+'f} Deg'
                if not hasattr(ax,'yfmt'):
                    ymin,ymax,ystep = [f(ax._err.get_children()[0].get_data()[1]) for f in [np.min,np.max,len]]
                    
                    ax.mean_y_power = roundPower((ymax-ymin)/ystep)
                    ax.yfmt = r'Int = {:.'+str(ax.mean_y_power)+'f} cts'

                return ', '.join([ax.xfmt.format(xdata),ax.yfmt.format(ydata)])

            ax.format_coord = lambda format_xdata,format_ydata:format_coord(ax,format_xdata,format_ydata)
        else: # plot a 2D image with twoTheta vs z
            # Set all masked out points to Nan
            intensity[self.mask] = np.nan

            if 'colorbar' in kwargs:
                colorbar = kwargs['colorbar']
                del kwargs['colorbar']
            else:
                colorbar = False
            
            picture = np.nansum(intensity,axis=0)
            picture[self.mask.all(axis=0)] = np.nan
            ax._pcolormesh = ax.pcolormesh(np.abs(self.twoTheta),self.pixelPosition[2],picture,shading='auto')

            if colorbar:
                ax._col = fig.colorbar(ax._pcolormesh)
                ax._col.set_label('Intensity [cts/Monitor]')
                

            ax.set_xlabel(r'$2\theta$ [deg]')
            ax.set_ylabel(r'z [m]')

        return ax

    @KwargChecker()
    def save(self,filePath,compression=6):
        """Save data file in hdf format.
        
        Args:

            - filePath (path): Path into which file is to be saved

        Kwargs:

            - compression (int): Compression level used by gzip

        """
        raise ValueError('Saving a ZEBRA scan is refused: the format that was written is that of DMC, which this package does not read')

    def __eq__(self,other):
        return len(self.difference(other))==0
    
    def difference(self,other,keys = set(['sample.name','wavelength','counts','A3','twoTheta','fileType','monitor'])):
        """Return the difference between two data files by keys"""
        dif = []
        if not set(self.__dict__.keys()) == set(other.__dict__.keys()): # Check if same generation and type (hdf or nxs)
            return list(set(self.__dict__.keys())-set(other.__dict__.keys()))

        comparisonKeys = keys
        for key in comparisonKeys:
            skey = self
            okey = other
            while '.' in key:
                baseKey,*keys = key.split('.')
                skey = getattr(skey,baseKey)
                okey = getattr(okey,baseKey)
                key = '.'.join(keys)
            if isinstance(skey,np.ndarray):
                try:
                    if not np.all(np.isclose(skey,okey)):
                        if not (np.all(np.isnan(skey)) and np.all(np.isnan(okey))):
                            dif.append(key)
                except (TypeError, AttributeError,ValueError):
                    if np.all(skey!=okey):
                        dif.append(key)
            elif not np.all(getattr(skey,key)==getattr(okey,key)):
                dif.append(key)
        return dif


    @property
    def counts(self):
        # Lazy-cache the background-subtracted counts. Previously this
        # re-opened the HDF5 file and re-allocated on every access, which
        # dominated single-crystal reduction time when called per chunk.
        # Invalidated by subtractBkgRange / directSubtractDS by setting
        # self._counts = None alongside self._background = newBG.
        if self._counts is None:
            raw = self._fromFile()
            if self.hasBackground:
                frames = self._backgroundFrames()
                if self._backgroundScale is None or np.all(self._backgroundScale == 1):
                    raw = difference(raw,frames) # (ZEBRA) unsigned counts: it may go below zero
                else: # step by step: the scaled background is as large as the counts
                    raw = raw.astype(float)
                    for i in range(len(raw)):
                        raw[i] -= self.backgroundSliced(i)
            self._counts = raw
        return self._counts.reshape(self.countShape)

    @property
    def rawCounts(self):
        """The counts as they were counted, without the subtraction of a background."""
        if not self.hasBackground:
            return self.counts
        return self._fromFile()

    def _fromFile(self):
        """(ZEBRA) The counts as they are in the file, (frame, row, column): the file stores (frame, column, row)."""
        filePath = os.path.join(self.folder,self.fileName)
        if getattr(self,'_fileIdentity',None) not in (None,fileIdentity(filePath)):
            raise ValueError('{}: the file has changed since it was loaded'.format(self.fileName))
        raw = readCounts(filePath)
        frames,rows,columns = self.countShape
        if raw.shape != (frames,columns,rows):
            raise ValueError('{}: the counts have the shape {}, not {}'.format(self.fileName,raw.shape,(frames,columns,rows)))
        return np.ascontiguousarray(raw.swapaxes(1,2))

    @property
    def variance(self):
        """Variance of the counts: that of what was counted, plus that of the background, scaled as the background is. The steps are taken as
        independent, although they can share a background. Integration does not use it: its errors of subtracted data are as before."""
        if not self.hasBackground:
            return self.counts
        if not self._variance is None:
            return self._variance.reshape(self.countShape)
        counts,background = self.counts,self.background # (a background in the file is read here)
        scale = 1.0 if self._backgroundScale is None else np.reshape(self._backgroundScale,(-1,1,1))
        return np.maximum(counts+background*(1+self._backgroundVariance*scale),0)

    def clearCache(self):
        """Release the cached counts (355 MB for a scan of 301 steps). They
        are read again from the file when next needed. A background held in
        memory is kept: it may exist nowhere else."""
        self._counts = None

    def countsSliced(self,sl):
        # Force full cache population via the property, then slice. Previous
        # behaviour re-read the HDF5 slice from disk on every call, which
        # dominated reduction time in workflows that call countsSliced once
        # per chunk over many chunks (cut1D, cutQPlane, binData3D).
        return self.counts[sl]

    @property
    def background(self):
        return self.backgroundSliced(slice(None))

    def _backgroundFrames(self):
        """The background before it is scaled to the monitor of the steps (self._backgroundScale)."""
        if self._background is None:
            with hdf.File(os.path.join(self.folder,self.fileName),mode='r') as f:
                bg = np.array(f.get(HDFCountsBG))
                self._backgroundScale = f[HDFCountsBG].attrs.get('scale')
                self._backgroundVariance = f[HDFCountsBG].attrs.get('variance',0.0)
            if self.backgroundType != 'powder':
                if self.fileType == 'powder':
                    bg = bg.sum(axis=(0,1))
                bg = bg.reshape(self.countShape)
            self._background = bg
        bg = self._background
        if bg.size != np.prod(self.countShape):
            # A 'powder' background is one detector frame applied to every
            # scan step. Broadcast it rather than caching nSteps copies.
            return np.broadcast_to(bg.reshape(self.countShape[1:]),self.countShape)
        return bg.reshape(self.countShape)

    def backgroundSliced(self,sl):
        # Force full cache population via the property, then slice.
        frames = self._backgroundFrames()[sl]
        if self._backgroundScale is None:
            return frames
        return frames*np.broadcast_to(np.reshape(self._backgroundScale,(-1,1,1)),self.countShape)[sl]
    
            

    @property
    def intensity(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.fileType.lower() == 'singlecrystal':
                return np.divide(self.counts,self.normalization[np.newaxis])
            else:
                return np.divide(self.counts,self.normalization)

    
    def intensitySliced(self,sl):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.fileType.lower() == 'singlecrystal':
                counts = self.countsSliced(sl)
                if counts.ndim == 2: # one step: the same shape intensity[sl] has
                    return np.divide(counts,self.normalization)
                return np.divide(counts,self.normalization[np.newaxis])
            else:
                return np.divide(self.countsSliced(sl),self.normalization)
            #return np.divide(self.countsSliced(sl),self.normalization[sl])

    

    def InteractiveViewer(self,**kwargs):
        if not self.fileType.lower() in ['singlecrystal','powder'] :
            raise AttributeError('Interactive Viewer can only be used for the new data files. Either for powder or for a single crystal A3 scan')
        
        # The axes of the viewer are one row and one column: those through the middle of the panel. Off it the
        # angles of a tilted panel are others.
        column,row = [int(np.clip(round(offset),0,size-1)) for offset,size in zip(self.pixelOffset,self.countShape[:0:-1])]
        twoTheta = np.repeat(self.twoTheta[row][np.newaxis],self.countShape[1],axis=0)
        pixelPosition = np.array(self.pixelPosition)
        pixelPosition[2] = self.nuPixel[:,column][:,np.newaxis]
        ylabel = 'nu [deg], middle column'
        # (ZEBRA) along the flat panel runs gamma, not 2theta once the arm is lifted (cos 2theta = cos gamma cos nu)
        labels = {} if flatPanel.CYLINDER else {'xlabel': 'gamma [deg], middle row'}
        # the frames that can be used, in the order of the angle that moves: the viewer turns a falling list of values
        # round, but not the counts that belong to it
        use = np.flatnonzero(~self.frameMask)
        scanParameter,values,unit = {'omega':('A3',self.A3,'deg'),'phi':('phi',self.phiRaw,'deg'),'chi':('chi',self.chi,'deg')}.get(
            self.scanAxis,('frame',np.arange(len(self),dtype=float),None))
        use = use[np.argsort(np.asarray(values)[use],kind='stable')]
        data = np.array(self.intensity[use],dtype=np.float32)
        data[self.mask[use]] = np.nan

        return InteractiveViewer.InteractiveViewer(data,twoTheta,pixelPosition,np.asarray(values)[use],frames=use,scanParameter = scanParameter,scanValueUnit=unit,ylabel = ylabel,colorbar=True,**dict(labels,**kwargs))

    @property
    def correctedTwoTheta(self):
        return 2.0*np.rad2deg(np.arcsin(self.wavelength*self.Q[0]/(4*np.pi)))[np.newaxis].repeat(self.Q.shape[0],axis=0)

    

    @property
    def phi(self):
        if self.fileType.lower() == 'singlecrystal':
            return np.rad2deg(np.arctan2(self.q[None][2],np.linalg.norm(self.q[None][:2],axis=0)))
        else:
            return np.rad2deg(np.arctan2(self.qLocal[2],np.linalg.norm(self.qLocal[:2],axis=0)))
        
    def setProjectionVectors(self,p1,p2,p3=None):
        """Set or update the projection vectors used for the View3D
        
        Args:

            - p1 (list): New primary projection, in HKL

            - p2 (list): New secondary projection, in HKL

        Kwargs:

            - p3 (list): New tertiary projection, in HKL. If None, orthogonal to p1 and p2 (default None)
        """
        self.sample.setProjectionVectors(p1=p1,p2=p2,p3=p3)


class SingleCrystalDataFile(DataFile):
    def __init__(self,fileType,*args,**kwargs):
        super(SingleCrystalDataFile,self).__init__(fileType,*args,**kwargs)
        self.fileType = 'SingleCrystal'
        if len(self.countShape) == 4: # from a file; a copy of a data file has its shape already
            self.countShape = (self.countShape[0]*self.countShape[1],128,256)

    def calcualteHKLToA3A4Z(self,H,K,L,Print=True,A4Sign=-1):
        flatPanel.onlyForCylinder('calcualteHKLToA3A4Z')
        Qx,Qy,Qz = self.sample.calculateHKLToQxQyQz(H,K,L)
        if Print:
            A3, A4, z = converterToA3A4Z(Qx,Qy,Qz,Ki=self.Ki,Kf=self.Ki,A4Sign=A4Sign,radius=self.radius)
            print(f'Calculated angles for ({H},{K},{L}): \nA3: {np.round(A3,3)} \nA4: {np.round(A4,3)} \nz: {np.round(z,5)}\n')
            print('Disclaimer: You might want to use a peak 180 or 360 deg away.\n')
            if A3 < -180:
                print(f'Alternative A3: {np.round(A3+180,3)} or {np.round(A3+360,3)}')
            if -180 < A3 < 0:
                print(f'Alternative A3: {np.round(A3+180,3)}')
            if 0 < A3 < 180:
                print(f'Alternative A3: {np.round(A3+180,3)} or {np.round(A3-180,3)}')
        else:
            return converterToA3A4Z(Qx,Qy,Qz,Ki=self.Ki,Kf=self.Ki,A4Sign=A4Sign,radius=self.radius)

    

class PowderDataFile(DataFile):
    def __init__(self,fileType,*args,**kwargs):
        super(PowderDataFile,self).__init__(fileType,*args,**kwargs)
        self.fileType = 'Powder'

        if 'forcePowder' in kwargs:
            if kwargs['forcePowder']:
                if self.hasBackground:
                    self._variance = np.sum(self.variance,axis=(0,1))
                self._counts = np.sum(self.counts,axis=(0,1))
                self.countShape = (1,128,1152)
                self.monitor = np.array([np.sum(self.monitor)])
        self.counts.shape = (1,128,1152)


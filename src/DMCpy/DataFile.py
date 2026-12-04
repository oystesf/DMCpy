# SPDX-License-Identifier: MPL-2.0
import h5py as hdf
import datetime
from h5py._hl import attrs
import numpy as np
import pickle as pickle
import matplotlib.pyplot as plt
import pandas as pd
import DMCpy
import os.path
from DMCpy import InteractiveViewer
from DMCpy.TasUBlibDEG import converterToA3A4Z

import warnings

import copy
import zlib
from concurrent.futures import ThreadPoolExecutor
from DMCpy._tools import KwargChecker, MPLKwargs, roundPower
from DMCpy import Sample
from DMCpy.FileStructure import HDFCounts, HDFCountsBG, HDFTranslation, HDFTranslationAlternatives, HDFTranslationDefault, HDFTranslationFunctions
from DMCpy.FileStructure import HDFInstrumentTranslation, HDFInstrumentTranslationFunctions, extraAttributes, possibleAttributes 
from DMCpy.FileStructure import HDFTypes, HDFUnits, shallowRead, checkSteps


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


#: Distance between two rows of the detector (m): the pitch of its read-out strips
STRIP_PITCH = 1.6e-3


@KwargChecker(include=['radius','twoTheta','verticalPosition','twoThetaPosition','forcePowder','sampleOffsetZ','beamFollowsSample']+list(HDFTranslation.keys()))
def loadDataFile(fileLocation=None,fileType='Unknown',unitCell=None,forcePowder=False,**kwargs):
    """Load DMC data file, either powder or single crystal data.
    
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

    A3 = shallowRead([fileLocation],['A3'])[0]['A3']

    se_r = shallowRead([fileLocation],['se_r'])[0]['se_r']
    
    T = 'Unknown' # type of datafile

    if A3 is None: # there is no A3 values at all
        T = 'powder'
        
    elif (len(A3) == 1 and bool(se_r.any()) is False) or forcePowder:
        T = 'powder'
    else:
        T = 'singlecrystal'

    ## here be genius function to determine type of data
    
    if fileType.lower() == 'powder' or T == 'powder':
        df = PowderDataFile(fileLocation,unitCell=unitCell,forcePowder=forcePowder)
    elif fileType.lower() == 'singlecrystal' or T == 'singlecrystal':
        df = SingleCrystalDataFile(fileLocation,unitCell=unitCell)
    else:
        df = DataFile(fileLocation,unitCell=unitCell)


    repeats = df.countShape[1]
    # Insert standard values if not present in kwargs
    if not 'radius' in kwargs:
        kwargs['radius'] = 0.8

    if not 'verticalPosition' in kwargs:
        # The detector is read out in strips 1.6 mm apart (specification of the
        # detector), which puts the centres of 128 rows at +-101.6 mm. Until
        # 2026 this was linspace(-0.1, 0.1), a pitch of 1.575 mm; the bend of
        # powder lines on the detector gives 1.020(2) of that, i.e. 1.6 mm.
        kwargs['verticalPosition'] = (np.arange(repeats)-0.5*(repeats-1))*STRIP_PITCH

    if 'sampleOffsetZ' in kwargs:
        temp_sampleOffsetZ = kwargs['sampleOffsetZ']
        del kwargs['sampleOffsetZ']
    else:
        temp_sampleOffsetZ = None
    # which beam model a sample height is turned into Q with: before the height is set
    if 'beamFollowsSample' in kwargs:
        df.beamFollowsSample = bool(kwargs['beamFollowsSample'])
        del kwargs['beamFollowsSample']

    # Overwrite parameters provided in the kwargs
    for key,item in kwargs.items():
        setattr(df,key,item)
        
    if 'twoThetaPosition' in kwargs:
        if not 'twoTheta' in kwargs:
            df.twoTheta = np.linspace(0,-132,9*128)+df.twoThetaPosition
        else:
            df.twoTheta = kwargs['twoTheta']
    elif 'twoTheta' in kwargs:
        df.twoTheta = kwargs['twoTheta']
    
    if temp_sampleOffsetZ is None:
        df.initializeQ()
    else:
        df.sampleOffsetZ = temp_sampleOffsetZ
    df.loadNormalization()

    year,month,date = [int(x) for x in df.startTime.replace('T',' ').split(' ')[0].split('-')]
    if year == 2022:
        df.mask[:,-2,:] = True

    if year == 2023:
        df.mask[:,-1,:] = True
        df.mask[:,:,-1] = True

    # A pixel with no efficiency has no intensity, only a division by zero.
    # (The normalization of a powder file has a leading axis of one, that of
    # a single-crystal file has none.)
    dead = np.asarray(df.normalization)<=0
    if dead.size == int(np.prod(df.mask.shape[1:])):
        df.mask[:,dead.reshape(df.mask.shape[1:])] = True

    return df



class DataFile(object):
    _backgroundScale = None # factor of the background for every step
    _backgroundVariance = 0.0 # variance of the background, before it is scaled, over the background
    _variance = None # of a scan that was summed to a powder file
    @KwargChecker()
    def __init__(self, file=None,unitCell=None,forcePowder=False):
        self.fileType = 'DataFile'
        self._twoThetaOffset = 0.0
        self.monochromatorDistance = 2.82 # 
        self._counts = None
        self._background = None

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

            self.sample = Sample.Sample(sample=f.get(HDFTranslation['sample']))
            self.countShape = f.get(HDFCounts).shape
            self.hasBackground = not f.get(HDFCountsBG) is None
            # load standard things using the shallow read
            instr = getInstrument(f)

            if not f.get('/entry/reduction') is None: # Data file is a merged/reduced data file
                red = f['/entry/reduction']

                # Complicated way to avoid having to guess the name of the reduction algorithm.....
                self.original_files = np.asarray([name.decode('UTF8') for name in list(red.values())[0].get('rawdata')]) 
                
            for parameter in HDFTranslation.keys():
                if parameter in ['unitCell','sample','unitCell']:
                    continue
                if parameter in HDFTranslationAlternatives:
                    for entry in HDFTranslationAlternatives[parameter]:
                        value = np.array(f.get(entry))
                        if not value.shape == ():
                            break

                elif parameter in HDFTranslation:
                    value = np.array(f.get(HDFTranslation[parameter]))
                    TrF= HDFTranslationFunctions
                elif parameter in HDFInstrumentTranslation:
                    value = np.array(instr.get(HDFInstrumentTranslation[parameter]))
                    TrF= HDFInstrumentTranslationFunctions

                if value.shape == () or value is None:
                    value = HDFTranslationDefault[parameter]

                else:
                    for func,args in TrF[parameter]:
                        value = getattr(value,func)(*args)
                
                setattr(self,parameter,value)
                
        self.countShape = (1,*self.countShape) # Standard shape
        if not unitCell is None:
            self.sample.unitCell = unitCell
    
    def initializeQ(self):
        if len(self.twoTheta.shape) == 2:
            self.twoTheta, z = np.meshgrid(self.twoTheta[0].flatten(),self.verticalPosition,indexing='xy')
        else:
            self.twoTheta, z = np.meshgrid(self.twoTheta.flatten(),self.verticalPosition,indexing='xy')
            
        self.pixelPosition = np.array([-self.radius*np.sin(np.deg2rad(self.twoTheta)),
                                    self.radius*np.cos(np.deg2rad(self.twoTheta)),
                                    -z]).reshape(3,*self.countShape[1:])
        
        
        #self.Monitor = self.monitor
        
        if np.any(np.isclose(self.monitor,0)): # error mode from commissioning
            self.monitor = np.ones(self.countShape[0])
        
        self.alpha = np.rad2deg(np.arctan2(self.pixelPosition[2],self.radius))
        # Above line makes an implicit call to the self.calculateQ method!
        
        self.calculateQ()
        self.generateMask(maskingFunction=None)


    
    def loadNormalization(self):
        # Load calibration
        try:
            if hasattr(self,'original_files'): # We are working with a converted/merged file
                name = self.original_files[0]
            else:
                name = self.fileName
            self.normalization, self.normalizationFile = findCalibration(name)
        except ValueError:
            self.normalizationFile = 'None'

        if self.normalizationFile == 'None':
            self.normalization = np.ones(self.countShape,dtype=float)
        else:
            
            if self.fileType.lower() == "singlecrystal": # A3 scan
                self.normalization = self.normalization#np.repeat(self.normalization[np.newaxis],self.countShape[0],axis=0)
                #self.normalization.shape = self.countShape
                #self.normalization = self.normalization.reshape(self.countShape)
            else:
                self.normalization = self.normalization.reshape(self.countShape)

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
            self._detector_position = np.array([0.0])
        return self._detector_position+self.twoThetaOffset

    @twoThetaPosition.setter
    def twoThetaPosition(self,twoTheta):
        if twoTheta is None:
            self._detector_position = np.array([0.0]*len(self.A3))
        elif np.isnan(twoTheta):
            self._detector_position = np.array([0.0]*len(self.A3))
        else:
            self._detector_position = np.asarray(twoTheta)
        self.twoTheta = np.repeat((np.linspace(0,-132,1152) + self._detector_position + self._twoThetaOffset)[np.newaxis],self.countShape[1],axis=0)
        if hasattr(self,'_Ki') and hasattr(self,'twoTheta'):
            self.calculateQ()

    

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
        self._twoThetaOffset = dTheta
        self.twoTheta = np.repeat((np.linspace(0,-132,1152) + self._detector_position + self._twoThetaOffset)[np.newaxis],self.countShape[1],axis=0)
        # The pixel positions are built from twoTheta, so they have to be
        # rebuilt for the offset to reach Q; calculateQ alone left Q unchanged.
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
            self.neu = np.rad2deg(np.arctan2(self.sampleOffsetZ,self.monochromatorDistance))
        else:
            self.neu = 0.0
        self.ki = np.array([0.0,np.cos(np.deg2rad(self.neu)),np.sin(np.deg2rad(self.neu))])*self.Ki# along ki=2pi/lambda with y (Lumsden2005)
        self.ki.shape = (3,1,1)

        seenFromSample = self.pixelPosition-np.array([0.0,0.0,self.sampleOffsetZ]).reshape(3,1,1)
        self.kf = self.Ki*seenFromSample/np.linalg.norm(seenFromSample,axis=0)

        if self.fileType.lower() == 'singlecrystal': # A3 Scan
            # rotate kf to correct for A3
            zero = np.zeros_like(self.A3)
            ones = np.ones_like(self.A3)
            self.rotMat = np.array([[np.cos(np.deg2rad(self.A3)),np.sin(np.deg2rad(self.A3)),zero],[-np.sin(np.deg2rad(self.A3)),np.cos(np.deg2rad(self.A3)),zero],[zero,zero,ones]])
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

        Returns:
            - ax (matplotlib axis): axis into which the detector is potted
        """

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()

        
        checkSteps(self,self.counts,('monitor',)) # (A3 is not used)
        if applyCalibration:
            intensity=self.intensity/self.monitor.reshape(-1,1,1)#1.0/self.normalization

        count_err = np.sqrt(self.counts)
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
            
            ax._pcolormesh = ax.pcolormesh(np.abs(self.twoTheta),self.pixelPosition[2],np.sum(intensity,axis=0),shading='auto')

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
        if os.path.exists(filePath):
            raise AttributeError('File already exists! ({})'.format(filePath))

        
        with hdf.File(filePath,'w') as f:
    
            # Create correct header info
            f.attrs['NeXus_Version'] = np.bytes_('4.4.0')
            f.attrs['file_name'] = np.bytes_(filePath)
            
            
            cT = datetime.datetime.now()
            
            f.attrs['file_time'] = np.bytes_('{}-{}-{} {}:{}:{}'.format(cT.year,cT.month,cT.day,cT.hour,cT.minute,cT.second))
            f.attrs['instrument'] = np.bytes_('DMC')
            f.attrs['owner'] = np.bytes_('Lukas Keller <lukas.keller@psi.ch>')

            entry = f.create_group('entry')
            entry.attrs['NX_class'] = np.bytes_('NXentry')
            entry.attrs['default'] = np.bytes_('data')

            # Generate file structure
            DMC = entry.create_group('DMC')
            DMC.attrs['NX_class'] = np.bytes_('NXinstrument')
            
            SINQ = DMC.create_group('SINQ')
            SINQ.attrs['NX_class'] = np.bytes_('NXsource')
            SINQ.attrs['name'] = np.bytes_('SINQ')
            SINQ.attrs['type'] = np.bytes_('Continuous flux spallation source')
            
            detector = DMC.create_group('detector')
            detector.attrs['NX_class'] = np.bytes_('NXdetector')

            if self.fileType.lower() != 'singlecrystal':
                position = detector.create_dataset('detector_position',data=np.array(self.twoThetaPosition))
            else:
                position = detector.create_dataset('detector_position',data=np.full(len(self),self.twoThetaPosition))
            
            position.attrs['units'] = np.bytes_('degree')

            summedCounts = detector.create_dataset('summed_counts',data=self.counts.sum(axis=0))
            summedCounts.attrs['units'] = np.bytes_('counts')
            
            
            # Generate structure of file
            
            
            
            mono = DMC.create_group('monochromator')
            mono.attrs['NX_class'] = np.bytes_('NXmonochromator')
            mono.attrs['type'] = np.bytes_('Pyrolytic Graphite')
            
            wavelength = mono.create_dataset('wavelength',data=np.array([self.wavelength]))
            wavelength.attrs['units'] = 'A'
            
            # data
            data = entry.create_group('data')
            data.attrs['NX_class'] = np.bytes_('NXdata')
            data.attrs['signal'] = np.bytes_('data')
            
            Monitor = entry.create_group('monitor')
            Monitor.attrs['NX_class'] = np.bytes_('NXmonitor')
            
            
            user = entry.create_group('user')
            user.attrs['NX_class'] = np.bytes_('NXuser')
            
            
            for key,value in HDFTranslation.items():
                if value is None: continue
                if key in ['counts','summedCounts','wavelength','detector_position','twoThetaPosition']: continue
                if 'sample' in value: continue
                selfValue = HDFTypes[key](getattr(self,key))
                
                newEntry = f.create_dataset(value,data=selfValue)
                if key in HDFUnits:
                    newEntry.attrs['units'] = np.bytes_(HDFUnits[key])

                    
            
            sample = entry.create_group('sample')
            sample.attrs['NX_class'] = np.bytes_('NXsample')
            
            a3 = sample.create_dataset('rotation_angle',data=self.A3)
            a3.attrs['units'] = 'degree'
            
            self.sample.saveToHdf(sample)
            
            
            
            # data
            data = entry['data']
            data.attrs['NX_class'] = np.bytes_('NXdata')
            data.attrs['signal'] = np.bytes_('data')
            
            if self.fileType.lower() != 'singlecrystal':
                Data = data.create_dataset('data',data=self.counts[0],compression=compression)
            else:
                Data = data.create_dataset('data',data=self.counts,compression=compression)
            Data.attrs['units'] = np.bytes_('A')
            
            # Create link to data in the right place
            data = detector['data'] = Data
            data.attrs['signal'] = np.int32(1)
            data.attrs['target'] = np.bytes_('/entry/DMC/detector/data')

            
            #entry['monitor/monitor'].attrs['units'] = np.bytes_('counts')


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
            raw = readCounts(os.path.join(self.folder,self.fileName)).reshape(self.countShape)
            if self.hasBackground:
                frames = self._backgroundFrames()
                if self._backgroundScale is None or np.all(self._backgroundScale == 1):
                    raw = raw - frames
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
        return readCounts(os.path.join(self.folder,self.fileName)).reshape(self.countShape)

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
        return InteractiveViewer.InteractiveViewer(self.intensity,self.twoTheta,self.pixelPosition,self.A3,scanParameter = 'A3',scanValueUnit='deg',colorbar=True,**kwargs)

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
        self.countShape = (self.countShape[0]*self.countShape[1],128,1152)

    def calcualteHKLToA3A4Z(self,H,K,L,Print=True,A4Sign=-1):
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


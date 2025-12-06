import sys
import os
import pprint

# Add parent directory to path to import pyass
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyass.peass import PEASS_ObjectiveMeasure

def test_peass():
    base_dir = '/home/esteve/dev/peass-master/v2.0.1/example'
    originalFiles = [os.path.join(base_dir, 'targetSrc.wav'), 
                     os.path.join(base_dir, 'interfSrc1.wav'), 
                     os.path.join(base_dir, 'interfSrc2.wav')]
    estimateFile = os.path.join(base_dir, 'targetEstimate.wav')

    options = {'destDir': './pyass/output/'}
    os.makedirs(options['destDir'], exist_ok=True)

    print("Running PEASS_ObjectiveMeasure...")
    res = PEASS_ObjectiveMeasure(originalFiles, estimateFile, options)
    
    print("Results:")
    pprint.pprint(res)

if __name__ == "__main__":
    test_peass()

import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from qpe.data import normalize,smoke_sample
from qpe.prompts import number
from qpe.physics import fit_motion,solve,json_object
from qpe.evaluate import evaluate
from qpe.rewards import reward_parts


class CoreTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(number('Work: 9.9 <answer>1.24</answer>'),1.24)
        self.assertIsNone(number('Maybe 25 m or 30 m'))
        self.assertEqual(number('<answer>-2e-3</answer>'),-.002)
        self.assertEqual(json_object('text {"prior":{},"target":{}}'),{'prior':{},'target':{}})

    def test_motion(self):
        t=np.arange(8,dtype=float)*.2
        p=np.array([10+3*t+2*t*t,5+4*t]).T
        for k in (1,5):
            v,a,e=fit_motion(t,p,k)
            np.testing.assert_allclose(v,[3,4],atol=1e-7)
            np.testing.assert_allclose(a,[4,0],atol=1e-7)
            self.assertLess(e,1e-7)

    def test_all_prior_target_pairs(self):
        t=list(np.arange(8,dtype=float)*.2)
        size={'kind':'size','unit':'m','mode':'length','points':[{'i':0,'p':[10,10],'q':[30,10]}]}
        motion=[{'i':i,'p':[10+20*x+5*x*x,10]} for i,x in enumerate(t)]
        vel={'kind':'velocity','unit':'m/s','mode':'instantaneous','time':0.,'points':motion}
        acc={'kind':'acceleration','unit':'m/s^2','mode':'magnitude','points':motion}
        specs=[(size,2.),(vel,2.),(acc,1.)]
        for ref,rv in specs:
            for target,tv in specs:
                for k in (1,5):
                    y,_=solve({'planar_fixed_camera':True,'prior':dict(ref,value=rv),'target':target},
                        f'{rv} {ref["unit"]}',t,100,100,k)
                    self.assertAlmostEqual(y,tv,places=6)
        with self.assertRaises(ValueError):
            solve({'planar_fixed_camera':False,'prior':dict(size,value=2),'target':vel},'2 m',t,100,100,1)

    def test_schema_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            pd.DataFrame({'Unnamed: 0':[2161,2162,2163,2164],
                'video_id':['a','b','c','d'],'question':['length','speed','length','acceleration'],
                'ground_truth_prior':['2 m']*4,'ground_truth_posterior':[2,10,10,10],
                'video_type':['S2MC','S3MC','V2MC','A3MC'],'inference_type':['SS','SD','DS','DD']}).to_csv(d/'gt.csv',index=False)
            m=normalize(d/'gt.csv')
            self.assertEqual(len(smoke_sample(m,2)),2)
            pd.DataFrame({'id':[2161,2162,2163],'parsed_value':[2,8,None]}).to_csv(d/'pred.csv',index=False)
            evaluate(d/'gt.csv',d/'pred.csv',d/'out')
            q=pd.read_csv(d/'out/per_question.csv')
            self.assertAlmostEqual(q.mra.iloc[0],1)
            self.assertEqual(q.mra.iloc[-1],0)
            self.assertEqual(q.valid.sum(),2)
            self.assertTrue((d/'out/per_prior_target.csv').exists())

    def test_reward(self):
        self.assertEqual(reward_parts('<answer>1</answer>',1),(1,1,1))
        self.assertEqual(reward_parts('not a number',1),(0,0,0))

    def test_video_timing(self):
        import cv2
        from qpe.video import sample
        with tempfile.TemporaryDirectory() as d:
            video=Path(d)/'test.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
            self.assertTrue(writer.isOpened())
            for i in range(10):
                writer.write(np.full((48,64,3),i*20,dtype=np.uint8))
            writer.release()
            frames,times,info=sample(video,4)
            self.assertEqual(len(frames),4)
            self.assertEqual(times,[0.,.3,.6,.9])
            self.assertEqual(info['fps'],10.)


if __name__=='__main__':
    unittest.main()

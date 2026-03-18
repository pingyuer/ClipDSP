BACKGROUND_CATEGORY = [
    'ground', 'land', 'grass', 'tree', 'building', 'wall', 'sky', 'lake',
    'water', 'river', 'sea', 'railway', 'railroad', 'keyboard', 'helmet',
    'cloud', 'house', 'mountain', 'ocean', 'road', 'rock', 'street', 'valley',
    'bridge', 'sign',
]

# BACKGROUND_CATEGORY = ['ground','land','grass','tree','building','wall','sky','lake','water','river','sea','railway','railroad','keyboard','helmet',
#                         'cloud','house','mountain','ocean','road','rock','street','valley','bridge','sign',
#                         ]#原始的
class_names = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
                   'bus', 'car', 'cat', 'chair', 'cow',
                   'diningtable', 'dog', 'horse', 'motorbike', 'person',
                   'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor',
                   ]
                   
new_class_names = ['aeroplane', 'bicycle', 'bird avian', 'boat', 'bottle',
                   'bus', 'car', 'cat', 'chair seat', 'cow',
                   'diningtable', 'dog', 'horse', 'motorbike', 'person with clothes,people,human',
                   'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor screen',
                   ]
# new_class_names2 = [
#     'aeroplane, airplane, aircraft, plane, jet',#1
#     'bicycle, bike, cycle, pushbike',#2
#     'bird, avian, birdie, fowl',#3
#     'boat, vessel, ship, watercraft',#4
#     'bottle, flask, container, jar',#5 
#     'bus, coach, citybus, transit bus',#6
#     'car, automobile, sedan, vehicle',#7
#     'cat, feline, house cat, kitty',#8
#     'chair, seat, armchair, stool',#9
#     'cow, cattle, bovine, heifer',#10
#     'diningtable, dinner table, dining table, banquet table',#11
#     'dog, canine, puppy, doggo',#12
#     'horse, equine, stallion, mare',#13
#     'motorbike, motorcycle, bike, scooter',#14
#     'person with clothes, people, human',#15
#     'pottedplant, houseplant, potted plant, indoor plant',#16
#     'sheep, ewe, ram, lamb, ovine',#17
#     'sofa, couch, settee, loveseat',#18
#     'train, locomotive, railcar, railway train',#19
#     'tvmonitor, screen, television, display'
# ]
new_class_names2 = [
'aeroplane', 'bicycle with wheels,bicycle,bike,cycle','bird avian','boat,vessel,ship,watercraft', 'bottle',
                   'bus,coach,citybus,transit bus,shuttle','car,automobile,sedan,vehicle,coupe,hatchback', 'cat', 'chair seat', 'cow,cattle,bovine,heifer',
                   'diningtable,dinner table,dining table,banquet table', 'dog with tail,dog,canine,puppy', 'horse with mane,horse,equine,stallion','motorbike', 'person with clothes,people,human',
                   'pottedplant', 'sheep', 'sofa with cushion,sofa,couch,loveseat' , 'train', 'tvmonitor screen,tvmonitor,screen,television']
# ]#有效
# new_class_names2 = [
# 'aeroplane', 'bicycle with wheels, bicycle, bike, cycle','bird avian','boat, vessel, ship, watercraft', 'bottle',
#                    'bus, coach, citybus, transit bus, shuttle','car, automobile, sedan, vehicle, coupe, hatchback', 'cat with tail, cat, feline, housecat',  'chair seat',  'cow, cattle, bovine, heifer',
#                    'diningtable, dinner table, dining table, banquet table', 'dog with tail, dog, canine, puppy', 'horse with mane, horse, equine, stallion','motorbike', 'person with clothes, people, human',  
#                    'pottedplant', 'sheep', 'sofa with cushion, sofa, couch, loveseat',  'train', 'tvmonitor screen, tvmonitor, screen, television'
# ]#有效

# new_class_names2 = [
#     # ↓↓↓ 本轮新增锚点的类别 ↓↓↓
#     'aeroplane with wings, aeroplane, airplane, aircraft, jet',
#     'bicycle with wheels, bicycle, bike, cycle',                       # 已验证有效，保留
#     'bird with wings, bird, avian, songbird',
#     'boat with deck, boat, vessel, ship, watercraft',
#     'bottle with cap, bottle, flask, container, jar',
#     'bus with doors, bus, coach, citybus, transit bus',
#     'car with wheels, car, automobile, sedan, coupe',
#     'cat with tail, cat, feline, housecat',
#     'chair with backrest, chair, seat, armchair',
#     'cow with horns, cow, cattle, bovine, heifer',
#     'diningtable with legs, dining table, dinner table, banquet table',
#     'dog with tail, dog, canine, puppy',                               # 已验证有效，保留
#     'horse with mane, horse, equine, stallion',                        # 已验证有效，保留
#     'motorbike with engine, motorbike, motorcycle, scooter',
#     'person with clothes, person, people, human',                      # 已验证有效，保留
#     'pottedplant with leaves, potted plant, houseplant, indoor plant',
#     'sheep with wool, sheep, ewe, lamb',
#     'sofa with cushion, sofa, couch, loveseat',                        # 已验证有效，保留
#     'train on rails, train, locomotive, railcar',
#     'tvmonitor screen, tvmonitor, screen, television'                  # 已验证有效, 保留
# ]

# new_class_names2 = ['aeroplane', 'bicycle with wheels, bicycle, bike, cycle', 'bird avian','boat, vessel, ship', 'bottle',
#                    'bus, coach, citybus', 'car, automobile, sedan, vehicle, coupe, hatchback', 'cat with tail, cat, feline, housecat', 'chair seat', 'cow, cattle, bovine',
#                  'diningtable with legs, diningtable, dining table, dinner table', 'dog with tail, dog, canine, puppy', 'horse with mane, horse, equine, stallion', 'motorbike, motorcycle, scooter', 'person with clothes, person, people, human',
#                    'pottedplant', 'sheep', 'sofa with cushion, sofa, couch, loveseat' , 'train','tvmonitor screen, tvmonitor, screen, television']
# new_class_names2=['aeroplane, aeroplane features wide fuselage.', 
#                   'bicycle, bicycle features curved brakes along with small chain.', 
#                   'bird avian, bird has rough plumage and straight wings.', 
#                   'boat, boat has smooth mast and wide engine.', 
#                   'bottle, bottle features thin surface.',
#                     'bus, bus has modern chassis and wide seats.', 
#                     'car, car has smooth wheels and large taillights.', 
#                     'cat, cat has smooth claws and round eyes.',
#                       'chair seat, chair features thin backrest.', 
#                       'cow, cow shows rough horns as well as wide udders.',
#                         'diningtable, dining table features short surface.', 
#                         'dog, dog features short ears.', 
#                         'horse, horse has large back and classic hooves.', 
#                         'motorbike, motorbike has bright exhaust and compact wheels.', 
#                         'person with clothes,people,human, person has pointed posture and small hands.', 
#                         'pottedplant, potted plant has clear branches and adjustable soil surface.', 
#                         'sheep, sheep has small coat and round legs.',
#                           'sofa, sofa features cushioned backrest.', 
#                           'train, train has modern wheels and smooth doors.', 
#                           'tvmonitor screen, tv monitor has sleek screen and clear panel.']

class_names_coco = ['person','bicycle','car','motorbike','aeroplane',
                    'bus','train','truck','boat','traffic light',
                    'fire hydrant','stop sign','parking meter','bench','bird',
                    'cat','dog','horse','sheep','cow',
                    'elephant','bear','zebra','giraffe','backpack',
                    'umbrella','handbag','tie','suitcase','frisbee',
                    'skis','snowboard','sports ball','kite','baseball bat',
                    'baseball glove','skateboard','surfboard','tennis racket','bottle',
                    'wine glass','cup','fork','knife','spoon',
                    'bowl','banana','apple','sandwich','orange',
                    'broccoli','carrot','hot dog','pizza','donut',
                    'cake','chair','sofa','pottedplant','bed',
                    'diningtable','toilet','tvmonitor','laptop','mouse',
                    'remote','keyboard','cell phone','microwave','oven',
                    'toaster','sink','refrigerator','book','clock',
                    'vase','scissors','teddy bear','hair drier','toothbrush',
]

new_class_names_coco = ['person with clothes,people,human','bicycle','car','motorbike','aeroplane',
                    'bus','train','truck','boat','traffic light',
                    'fire hydrant','stop sign','parking meter','bench','bird avian',
                    'cat','dog','horse','sheep','cow',
                    'elephant','bear','zebra','giraffe','backpack,bag',
                    'umbrella,parasol','handbag,purse','necktie','suitcase','frisbee',
                    'skis','sknowboard','sports ball','kite','baseball bat',
                    'glove','skateboard','surfboard','tennis racket','bottle',
                    'wine glass','cup','fork','knife','dessertspoon',
                    'bowl','banana','apple','sandwich','orange',
                    'broccoli','carrot','hot dog','pizza','donut',
                    'cake','chair seat','sofa','pottedplant','bed',
                    'diningtable','toilet','tvmonitor screen','laptop','mouse',
                    'remote control','keyboard','cell phone','microwave','oven',
                    'toaster','sink','refrigerator','book','clock',
                    'vase','scissors','teddy bear','hairdrier,blowdrier','toothbrush',
                    ]


BACKGROUND_CATEGORY_COCO = ['ground','land','grass','tree','building','wall','sky','lake','water','river','sea','railway','railroad','helmet',
                        'cloud','house','mountain','ocean','road','rock','street','valley','bridge',
                        ]

Poids : 79400 ; biais : 110 ; total : 79510 parametres

| Calcule                                  |  octets |     SRAM |    Flash |
|---|---:|---:|---:|
| Matrices W en float32                    |  317600 |  117.5 % |   15.1 % |
| Matrices W en int8                       |   79400 |   29.4 % |    3.8 % |
| Biais en float32                         |     440 |    0.2 % |    0.0 % |
| Echelle globale (1 float32)              |       4 |    0.0 % |    0.0 % |
| Echelles par couche (2 float32)          |       8 |    0.0 % |    0.0 % |
| Tampons entree+cachee+sortie (float32)   |    3576 |    1.3 % |    0.2 % |
| TOTAL parametres float32                 |  318040 |  117.6 % |   15.2 % |
| TOTAL parametres tout en int8            |   79510 |   29.4 % |    3.8 % |
| TOTAL W int8 + biais + 2 echelles        |   79848 |   29.5 % |    3.8 % |
|   ... + tampons, tout en RAM             |   83424 |   30.9 % |    4.0 % |

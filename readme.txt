==================================
ENG
==================================
Requerements:
Python 3.9 or newer, torch libarry installed
(optionally) Nvidia GPU

Content:
a model trained to generate integer based RNG
a model trained to generate byte based RNG
results of trying out these models

Description:
Both models have 5 files each - a training file, 2 files for already traind model, and 2 files for generating RNG with these models.
The training file contains everything needed to train a model, fell free to adjust training parameters and rerun it.
2 files for pretained model are automaticly generated. Don't change them manually. Should you retrain model, they will be automaticly replaced.
There are 2 files for generating RNG - one for generating raw output and one for generating human understandable numbers.
Raw generation is useful for to generate large ammount of numbers, used for testing porpuses.
Other file generates numbers that can be easelly understood by human, used for quick checks of model.

How to use:
Training:
	(as required) adjust training parameters
	run training file

Generating:
	if you wish to generate with default values, just run the file
	if you wish to generate with modified values, open comand line, navigate to location of the code, run it with desired parameters
	example of comand:
		python generate_raw_int --temperature 1 --top_k none

==================================
LAT
==================================
Prasības darbināšanai:
Python 3.9 vai jaunāks, ar uzinstalētu torch bibliotēku
(vēlams) Nvidia grafikas karti

Saturs:
modelis, kurš ģenerē gadījuma skaitļus no vairākiem cipariem
modelis, kurš ģenerē gadījuma skaitļus no baitiem cipariem
šo modeļu izmeiģinājumu rezultāti

Apraksts:
Abi modeļi sastāv no 5 failiem - apmācības faila, 2 iepriekšapmācīta modeļā failiem, un 2 filiem gadījuma skaitļu ģenerēšanai.
Apmācīsanas failā ir viss nepieciešamais nepieciešamais modeļa apmācīšanai, pēc lietotāja velmes apmācīšanas parametrus un atkārtoti to darbināt.
2 iepriekšapmācītā modeļa faili ir automātiski uzģenerēti. Patstāvīgi šo failo nemainiet. Atkārtoti darbinot apmācīšanas failu, pēc apmācīšanas, šie faili tiks automātiski aizstāti.
2 ģenerēšanas faili ģenerē gadījuma skaitļus dažādos veidos - neapstrādātus skaitļus un cilvēkam saprotamus skaitļus.
Neapstrādāto skaitļu ģenerēšana ir piemērota lielo skaitļu apjomu ģenerēšanai, kas ir noderīgs modeļa testēšans nolūkiem.
Otrs fails ģenerē cilvekam saprotamā veidā, tas ir noderīgs cilvēka modeļa pārbaudei.

Lietošanas pamācība:
Apmācīšana:
	(pēc nepieciešamības) izmainiet apmācīšanas parametrus
	darbiniet apmācīšans failu

Ģenerēšana:
	ja vēlaties ģenerēt ar noklusētajiem paramteriem, darbiniet failu
	Ja vēlaties ģenerēt ar mainītiem parametriem, atveriet komandrindu, norādiet vietu, kurā glabājas kods, darbiniet to ar izvēlētajiem parametriem
	darbināšans komandas piemērs:
		python generate_raw_int --temperature 1 --top_k none 
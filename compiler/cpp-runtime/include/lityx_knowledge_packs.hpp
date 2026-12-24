#ifndef LITYX_KNOWLEDGE_PACKS_HPP
#define LITYX_KNOWLEDGE_PACKS_HPP

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace lityx::ai {

struct KnowledgePair {
    const char* prompt;
    const char* response;
    bool deep_only;
};

struct KnowledgePackMeta {
    const char* name;
    const char* title;
    const char* description;
    size_t std_count;
    size_t deep_count;
};

inline std::string normalize_pack_name(const std::string& raw) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char c : raw) {
        if (!std::isspace(c)) s.push_back(static_cast<char>(std::tolower(c)));
    }
    if (s.rfind("std.", 0) == 0) s = s.substr(4);
    else if (s.rfind("std:", 0) == 0) s = s.substr(4);
    return s;
}

inline const KnowledgePair* get_aimath_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        // Core arithmetic & math rules (Standard)
        {"2 + 2 kaçtır?", "2 + 2 = 4 eder.", false},
        {"5 + 7 kaç eder?", "5 + 7 = 12 eder.", false},
        {"12 + 8 kaçtır?", "12 + 8 = 20 eder.", false},
        {"15 + 25 kaçtır?", "15 + 25 = 40 eder.", false},
        {"20 - 7 kaçtır?", "20 - 7 = 13 eder.", false},
        {"100 - 37 kaçtır?", "100 - 37 = 63 eder.", false},
        {"6 x 7 kaçtır?", "6 çarpı 7 = 42 eder.", false},
        {"8 x 9 kaçtır?", "8 çarpı 9 = 72 eder.", false},
        {"12 x 12 kaçtır?", "12 çarpı 12 = 144 eder.", false},
        {"56 / 8 kaçtır?", "56 bölü 8 = 7 eder.", false},
        {"144 / 12 kaçtır?", "144 bölü 12 = 12 eder.", false},
        {"Pi sayısı kaçtır?", "Pi (π) sayısı yaklaşık 3.14159 değerindedir ve çemberin çevresinin çapına oranını verir.", false},
        {"Üçgenin iç açıları toplamı kaçtır?", "Her üçgenin iç açıları toplamı 180 derecedir.", false},
        {"Karenin alanı nasıl hesaplanır?", "Bir kenar uzunluğu a olan karenin alanı A = a² (a çarpı a), çevresi ise 4 × a formülüyle bulunur.", false},
        {"Dairenin alanı nasıl hesaplanır?", "Yarıçapı r olan dairenin alanı A = π × r², çevresi ise C = 2 × π × r formülüyle hesaplanır.", false},
        {"Pisagor teoremi nedir?", "Dik üçgende dik kenarların kareleri toplamı hipotenüsün karesine eşittir: a² + b² = c².", false},
        {"Asal sayı nedir?", "Asal sayı, yalnızca 1'e ve kendisine tam bölünebilen 1'den büyük doğal sayıdır (örnek: 2, 3, 5, 7, 11, 13).", false},
        {"En küçük asal sayı kaçtır?", "En küçük ve tek çift asal sayı 2'dir.", false},
        {"Kök 64 kaçtır?", "64'ün karekökü (√64) = 8'dir çünkü 8 × 8 = 64 eder.", false},
        {"100'ün %25'i kaçtır?", "100'ün %25'i 25 eder.", false},
        {"2x + 4 = 10 ise x kaçtır?", "2x + 4 = 10 denkleminde 2x = 6 ve buradan x = 3 bulunur.", false},
        {"What is 12 + 8?", "12 + 8 equals 20.", false},
        {"What is the Pythagorean theorem?", "In a right triangle, a² + b² = c², where c is the hypotenuse.", false},

        // Deep mathematics curriculum
        {"9 + 14 kaçtır?", "9 + 14 = 23 eder.", true},
        {"18 + 27 kaçtır?", "18 + 27 = 45 eder.", true},
        {"45 + 55 kaçtır?", "45 + 55 = 100 eder.", true},
        {"73 + 19 kaçtır?", "73 + 19 = 92 eder.", true},
        {"250 + 350 kaçtır?", "250 + 350 = 600 eder.", true},
        {"50 - 18 kaçtır?", "50 - 18 = 32 eder.", true},
        {"84 - 29 kaçtır?", "84 - 29 = 55 eder.", true},
        {"1000 - 250 kaçtır?", "1000 - 250 = 750 eder.", true},
        {"3 x 4 kaçtır?", "3 çarpı 4 = 12 eder.", true},
        {"7 x 8 kaçtır?", "7 çarpı 8 = 56 eder.", true},
        {"9 x 9 kaçtır?", "9 çarpı 9 = 81 eder.", true},
        {"11 x 11 kaçtır?", "11 çarpı 11 = 121 eder.", true},
        {"15 x 15 kaçtır?", "15 çarpı 15 = 225 eder.", true},
        {"25 x 4 kaçtır?", "25 çarpı 4 = 100 eder.", true},
        {"16 x 5 kaçtır?", "16 çarpı 5 = 80 eder.", true},
        {"81 / 9 kaçtır?", "81 bölü 9 = 9 eder.", true},
        {"100 / 4 kaçtır?", "100 bölü 4 = 25 eder.", true},
        {"120 / 6 kaçtır?", "120 bölü 6 = 20 eder.", true},
        {"225 / 15 kaçtır?", "225 bölü 15 = 15 eder.", true},
        {"2 üzeri 3 kaçtır?", "2³ = 2 × 2 × 2 = 8 eder.", true},
        {"2 üzeri 5 kaçtır?", "2⁵ = 32 eder.", true},
        {"2 üzeri 10 kaçtır?", "2¹⁰ = 1024 eder.", true},
        {"3 üzeri 4 kaçtır?", "3⁴ = 81 eder.", true},
        {"5'in küpü kaçtır?", "5³ = 5 × 5 × 5 = 125 eder.", true},
        {"Bir sayının 0. kuvveti kaçtır?", "Sıfırdan farklı her sayının 0. kuvveti 1'e eşittir (a⁰ = 1).", true},
        {"Kök 9 kaçtır?", "√9 = 3'tür.", true},
        {"Kök 16 kaçtır?", "√16 = 4'tür.", true},
        {"Kök 25 kaçtır?", "√25 = 5'tir.", true},
        {"Kök 49 kaçtır?", "√49 = 7'dir.", true},
        {"Kök 81 kaçtır?", "√81 = 9'dur.", true},
        {"Kök 100 kaçtır?", "√100 = 10'dur.", true},
        {"Kök 144 kaçtır?", "√144 = 12'dir.", true},
        {"4 faktöriyel kaçtır?", "4! = 4 × 3 × 2 × 1 = 24 eder.", true},
        {"5 faktöriyel kaçtır?", "5! = 5 × 4 × 3 × 2 × 1 = 120 eder.", true},
        {"0 faktöriyel kaçtır?", "Matematikte 0! tanım gereği 1'e eşittir.", true},
        {"200'ün %10'u kaçtır?", "200'ün %10'u = 20 eder.", true},
        {"200'ün %20'si kaçtır?", "200'ün %20'si = 40 eder.", true},
        {"500'ün %50'si kaçtır?", "500'ün %50'si yarısıdır, yani 250 eder.", true},
        {"1/2 + 1/4 kaçtır?", "1/2 + 1/4 = 2/4 + 1/4 = 3/4 (0.75) eder.", true},
        {"1/3 + 1/6 kaçtır?", "1/3 + 1/6 = 2/6 + 1/6 = 3/6 = 1/2 eder.", true},
        {"3x = 21 ise x kaçtır?", "Her iki tarafı 3'e bölersek x = 7 bulunur.", true},
        {"5x - 10 = 15 ise x kaçtır?", "5x = 25 ve buradan x = 5 bulunur.", true},
        {"x + 9 = 15 denkleminin çözümü nedir?", "x = 15 - 9 işleminden x = 6 bulunur.", true},
        {"Dikdörtgenin alanı nasıl hesaplanır?", "Kısa kenarı a ve uzun kenarı b olan dikdörtgenin alanı A = a × b, çevresi 2 × (a + b) formülüyle hesaplanır.", true},
        {"Üçgenin alanı nasıl hesaplanır?", "Üçgenin alanı (taban × yükseklik) / 2 formülüyle hesaplanır.", true},
        {"Küpün hacmi nasıl bulunur?", "Bir ayrıtı a olan küpün hacmi V = a³ (a × a × a) ile hesaplanır.", true},
        {"Dörtgenin iç açıları toplamı kaçtır?", "Her dörtgenin iç açıları toplamı 360 derecedir.", true},
        {"Doğru açı kaç derecedir?", "Doğru açı 180 derecedir; tam açı ise 360 derecedir.", true},
        {"Dik açı kaç derecedir?", "Dik açı tam olarak 90 derecedir.", true},
        {"sin(0) ve sin(90) kaçtır?", "sin(0°) = 0 ve sin(90°) = 1 değerindedir.", true},
        {"cos(0) ve cos(90) kaçtır?", "cos(0°) = 1 ve cos(90°) = 0 değerindedir.", true},
        {"Trigonometride sin²x + cos²x toplamı kaçtır?", "Temel trigonometrik özdeşlik gereği sin²x + cos²x = 1'dir.", true},
        {"x²'nin türevi nedir?", "Kuvvet kuralı gereği d/dx(x²) = 2x'tir.", true},
        {"Sabit sayının türevi nedir?", "Herhangi bir sabit sayının türevi sıfırdır (0).", true},
        {"e sayısı (Euler sabiti) nedir?", "Doğal logaritmanın tabanı olan e sayısı yaklaşık 2.71828 değerindedir.", true},
        {"log10(100) kaçtır?", "10² = 100 olduğundan log₁₀(100) = 2'dir.", true},
        {"log2(8) kaçtır?", "2³ = 8 olduğundan log₂(8) = 3'tür.", true},
        {"Fibonacci dizisi nedir?", "Her terimin kendisinden önceki iki terimin toplamı olduğu sayı dizisidir: 1, 1, 2, 3, 5, 8, 13, 21...", true},
        {"OBEB ve OKEK nedir?", "OBEB iki sayıyı bölen en büyük ortak tam sayı, OKEK ise iki sayının ortak katlarının en küçüğüdür.", true},
        {"İki negatif sayının çarpımı nedir?", "İki negatif sayının çarpımı her zaman pozitif bir sayı verir ((-) × (-) = (+)).", true},
        {"Bir sayıyı 0'a bölebilir miyiz?", "Hayır, matematikte sıfıra bölme tanımsızdır.", true},
        {"Ortalama (aritmetik ortalama) nasıl bulunur?", "Sayıların toplamı sayı adedine bölünerek aritmetik ortalama bulunur.", true},
        {"What is the square root of 144?", "The square root of 144 is 12.", true},
        {"What is the derivative of x^2?", "The derivative of x^2 with respect to x is 2x.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_ailang_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        // Multilingual foundation (Standard)
        {"İngilizce 'merhaba' nasıl denir?", "İngilizcede merhaba 'Hello' veya 'Hi' şeklinde söylenir.", false},
        {"İngilizce 'teşekkür ederim' nasıl denir?", "İngilizcede teşekkür ederim 'Thank you' veya 'Thanks' demektir.", false},
        {"İngilizce 'günaydın' nedir?", "İngilizcede günaydın 'Good morning' demektir.", false},
        {"İngilizce 'iyi geceler' nasıl söylenir?", "İngilizcede iyi geceler 'Good night' şeklinde söylenir.", false},
        {"Almanca 'merhaba' nedir?", "Almancada merhaba 'Hallo' veya 'Guten Tag' (iyi günler) demektir.", false},
        {"Almanca 'teşekkür ederim' nasıl denir?", "Almancada teşekkür ederim 'Danke' veya 'Danke schön' demektir.", false},
        {"Fransızca 'merhaba' ve 'teşekkürler' nedir?", "Fransızcada merhaba 'Bonjour', teşekkürler ise 'Merci' demektir.", false},
        {"İspanyolca 'merhaba' ve 'günaydın' nedir?", "İspanyolcada merhaba 'Hola', günaydın 'Buenos días' demektir.", false},
        {"İtalyanca 'merhaba' nasıl denir?", "İtalyancada merhaba 'Ciao' veya resmi olarak 'Buongiorno' demektir.", false},
        {"Japonca 'merhaba' ve 'teşekkür ederim' nedir?", "Japoncada merhaba 'Konnichiwa', teşekkür ederim ise 'Arigatou gozaimasu' demektir.", false},
        {"Rusça 'merhaba' ve 'teşekkürler' nasıl söylenir?", "Rusçada merhaba 'Privet' (resmi: Zdravstvuyte), teşekkürler 'Spasibo' demektir.", false},
        {"Arapça 'merhaba' ve 'teşekkür ederim' nedir?", "Arapçada merhaba 'Merhaben' (selam: Esselamu aleyküm), teşekkür ederim 'Şükran' demektir.", false},
        {"Portekizce 'merhaba' ve 'teşekkürler' nedir?", "Portekizcede merhaba 'Olá', teşekkürler 'Obrigado' (erkek) / 'Obrigada' (kadın) demektir.", false},
        {"Korece 'merhaba' ve 'teşekkür ederim' nedir?", "Korecede merhaba 'Annyeonghaseyo', teşekkür ederim 'Gamsahamnida' demektir.", false},
        {"İngilizce 'Su' ve 'Ekmek' kelimeleri nelerdir?", "İngilizcede su 'Water', ekmek ise 'Bread' demektir.", false},
        {"İngilizce 1'den 5'e kadar sayılar nelerdir?", "1: One, 2: Two, 3: Three, 4: Four, 5: Five.", false},
        {"How do you say 'hello' and 'thank you' in Turkish?", "In Turkish, 'hello' is 'Merhaba' and 'thank you' is 'Teşekkür ederim'.", false},

        // Deep multilingual vocabulary, phrases & grammar
        {"İngilizce 'Nasılsın?' ve cevabı nasıl söylenir?", "'How are you?' (Nasılsın?) sorusuna 'I am fine, thank you' (İyiyim, teşekkürler) diye yanıt verilir.", true},
        {"İngilizce 'Görüşürüz' ve 'Hoşça kal' nasıl denir?", "Görüşürüz 'See you later', hoşça kal ise 'Goodbye' demektir.", true},
        {"İngilizce 'Lütfen' ve 'Özür dilerim' nedir?", "Lütfen 'Please', özür dilerim ise 'I am sorry' veya 'Excuse me' demektir.", true},
        {"İngilizce 'Evet' ve 'Hayır' nasıl yazılır?", "Evet 'Yes', hayır 'No' şeklinde yazılır.", true},
        {"İngilizce haftanın günleri nelerdir?", "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday.", true},
        {"İngilizce temel renkler nelerdir?", "Red (kırmızı), Blue (mavi), Green (yeşil), Yellow (sarı), Black (siyah), White (beyaz).", true},
        {"İngilizce 'Öğrenmek' ve 'Bilmek' fiilleri nelerdir?", "Öğrenmek 'to learn', bilmek 'to know', anlamak 'to understand' demektir.", true},
        {"Almanca 'Nasılsın?' nasıl sorulur?", "Almancada 'Wie geht es dir?' (resmi: Wie geht es Ihnen?) şeklinde sorulur.", true},
        {"Almanca 'Günaydın' ve 'İyi akşamlar' nedir?", "Almancada günaydın 'Guten Morgen', iyi akşamlar 'Guten Abend' demektir.", true},
        {"Almanca 'Evet' ve 'Hayır' nasıl denir?", "Almancada evet 'Ja', hayır 'Nein' demektir.", true},
        {"Almanca 1'den 5'e kadar sayılar nelerdir?", "1: Eins, 2: Zwei, 3: Drei, 4: Vier, 5: Fünf.", true},
        {"Almanca 'Su', 'Kitap' ve 'Ev' kelimeleri nelerdir?", "Su 'das Wasser', kitap 'das Buch', ev 'das Haus' demektir.", true},
        {"Fransızca 'Nasılsın?' ve 'İyiyim' nasıl denir?", "'Comment allez-vous?' veya 'Ça va?' diye sorulur; 'Ça va bien, merci' diye yanıtlanır.", true},
        {"Fransızca 'Görüşürüz' ve 'İyi akşamlar' nedir?", "Görüşürüz 'Au revoir' / 'À bientôt', iyi akşamlar 'Bonsoir' demektir.", true},
        {"Fransızca 'Evet', 'Hayır' ve 'Lütfen' nedir?", "Evet 'Oui', hayır 'Non', lütfen 'S'il vous plaît' demektir.", true},
        {"Fransızca 1'den 5'e kadar sayılar nelerdir?", "1: Un, 2: Deux, 3: Trois, 4: Quatre, 5: Cinq.", true},
        {"İspanyolca 'Teşekkür ederim' ve 'Lütfen' nedir?", "Teşekkür ederim 'Gracias', lütfen 'Por favor' demektir.", true},
        {"İspanyolca 'Nasılsın?' ve 'Görüşürüz' nasıl söylenir?", "Nasılsın '¿Cómo estás?', görüşürüz 'Hasta luego' veya 'Adiós' demektir.", true},
        {"İspanyolca 1'den 5'e kadar sayılar nelerdir?", "1: Uno, 2: Dos, 3: Tres, 4: Cuatro, 5: Cinco.", true},
        {"İtalyanca 'Teşekkürler' ve 'Lütfen' nasıl denir?", "İtalyancada teşekkürler 'Grazie', lütfen 'Per favore' demektir.", true},
        {"İtalyanca 'İyi akşamlar' ve 'Hoşça kal' nedir?", "İyi akşamlar 'Buonasera', hoşça kal 'Arrivederci' demektir.", true},
        {"İtalyanca 1'den 5'e kadar sayılar nelerdir?", "1: Uno, 2: Due, 3: Tre, 4: Quattro, 5: Cinque.", true},
        {"Portekizce 'Günaydın' ve 'İyi akşamlar' nedir?", "Günaydın 'Bom dia', iyi akşamlar 'Boa noite' demektir.", true},
        {"Rusça 'Evet', 'Hayır' ve 'Lütfen' nasıl söylenir?", "Evet 'Da', hayır 'Net', lütfen 'Pozhaluysta' demektir.", true},
        {"Rusça 'Günaydın' ve 'Nasılsın' nasıl söylenir?", "Günaydın 'Dobroye utro', nasılsın 'Kak dela?' demektir.", true},
        {"Arapça 'Hoş geldiniz' ve 'Günaydın' nedir?", "Hoş geldiniz 'Ehlen ve sehlen', günaydın 'Sabah el-hayr' demektir.", true},
        {"Arapça 'Evet' ve 'Hayır' nasıl denir?", "Arapçada evet 'Naam', hayır 'La' şeklinde söylenir.", true},
        {"Japonca 'Günaydın' ve 'İyi akşamlar' nedir?", "Japoncada günaydın 'Ohayou gozaimasu', iyi akşamlar 'Konbanwa' demektir.", true},
        {"Japonca 'Evet' ve 'Hayır' nasıl söylenir?", "Japoncada evet 'Hai', hayır 'Iie' demektir.", true},
        {"Japonca 1'den 5'e kadar sayılar nelerdir?", "1: Ichi, 2: Ni, 3: San, 4: Shi/Yon, 5: Go.", true},
        {"Korece 'Evet', 'Hayır' ve 'Hoşça kal' nedir?", "Evet 'Ne', hayır 'Aniyo', hoşça kal 'Annyeonghi gyeseyo' demektir.", true},
        {"Çince 'Merhaba' ve 'Teşekkürler' nasıl söylenir?", "Mandarin Çincesinde merhaba 'Nǐ hǎo', teşekkürler 'Xièxie' demektir.", true},
        {"Hollandaca 'Merhaba' ve 'Teşekkürler' nedir?", "Hollandacada merhaba 'Hallo', teşekkürler 'Dank je wel' demektir.", true},
        {"İngilizce zamanlar hangileridir?", "Temel olarak Past (geçmiş), Present (şimdiki/geniş) ve Future (gelecek) zamanları kullanılır.", true},
        {"Türkçe sondan eklemeli bir dil midir?", "Evet, Türkçe eklerin kelime kökünün sonuna eklendiği sondan eklemeli (agglutinative) bir dildir.", true},
        {"Dünyada en çok konuşulan diller hangileridir?", "İngilizce, Mandarin Çincesi, Hintçe, İspanyolca, Fransızca ve Arapça en yaygın diller arasındadır.", true},
        {"How do you say 'good morning' in French, German, and Spanish?", "French: Bonjour, German: Guten Morgen, Spanish: Buenos días.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_aiscience_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"Suyun kimyasal formülü nedir?", "Suyun kimyasal formülü H₂O'dur; iki hidrojen ve bir oksijen atomundan oluşur.", false},
        {"Işık hızı ne kadardır?", "Işığın boşluktaki hızı saniyede yaklaşık 299.792 kilometre (yaklaşık 300.000 km/s) hızındadır.", false},
        {"Newton'un ikinci yasası nedir?", "Newton'un ikinci hareket yasası F = m × a formülüyle ifade edilir; kuvvet kütle ile ivmenin çarpımına eşittir.", false},
        {"Fotosentez nedir?", "Bitkilerin güneş ışığı, su ve karbondioksit kullanarak besin (glikoz) ve oksijen üretmesi sürecidir.", false},
        {"Hücrenin enerji santrali hangi organeldir?", "Mitokondri, hücresel solunum ile ATP üreten hücre organelidir.", false},
        {"DNA nedir?", "DNA (Deoksiribonükleik asit), tüm canlıların genetik bilgisini taşıyan çift sarmallı moleküldür.", false},
        {"Güneş sistemindeki gezegenler sırasıyla nelerdir?", "Merkür, Venüs, Dünya, Mars, Jüpiter, Satürn, Uranüs ve Neptün.", false},
        {"En büyük gezegen hangisidir?", "Güneş sistemindeki en büyük gezegen bir gaz devi olan Jüpiter'dir.", false},
        {"Yerçekimi ivmesi Dünya'da yaklaşık kaçtır?", "Dünya yüzeyinde standart yerçekimi ivmesi yaklaşık 9.81 m/s²'dir.", false},
        {"Ohm yasası nedir?", "Elektrik devrelerinde gerilim (V), akım (I) ve direnç (R) arasındaki ilişki V = I × R şeklindedir.", false},
        {"pH ölçeği neyi ölçer?", "pH ölçeği bir çözeltinin asidik (0-7), nötr (7) veya bazik (7-14) olduğunu gösterir.", false},
        {"Atom çekirdeğinde neler bulunur?", "Atom çekirdeğinde pozitif yüklü protonlar ve yüksüz nötronlar bulunur; çevresinde ise elektronlar döner.", false},
        {"E = mc² formülü neyi açıklar?", "Einstein'ın kütle-enerji denkliği formülüdür; enerjinin (E) kütle (m) ve ışık hızının karesiyle (c²) ilişkisini gösterir.", false},

        // Deep science
        {"Newton'un birinci yasası (Eylemsizlik) nedir?", "Üzerine net bir kuvvet etki etmedikçe duran bir cisim durmaya, hareket halindeki cisim sabit hızla hareket etmeye devam eder.", true},
        {"Newton'un üçüncü yasası (Etki-Tepki) nedir?", "Her etki kuvvetine karşılık eşit büyüklükte ve zıt yönde bir tepki kuvveti oluşur.", true},
        {"Kinetik enerji ve potansiyel enerji farkı nedir?", "Kinetik enerji hareket enerjisidir (½mv²); potansiyel enerji ise konum veya yüksekliğe bağlı depo edilen enerjidir (mgh).", true},
        {"Ses boşlukta yayılır mı?", "Hayır, ses mekanik bir dalgadır; yayılmak için katı, sıvı veya gaz gibi bir ortama ihtiyaç duyar.", true},
        {"Işık yılı nedir?", "Işık yılı zaman değil mesafe birimidir; ışığın boşlukta bir yılda aldığı yaklaşık 9.46 trilyon km mesafedir.", true},
        {"Karbondioksitin formülü nedir?", "Karbondioksitin kimyasal formülü CO₂'dir.", true},
        {"Yemek tuzunun kimyasal formülü nedir?", "Sodyum klorür olan yemek tuzunun formülü NaCl'dir.", true},
        {"Hidrojen, Karbon ve Oksijenin atom numaraları nedir?", "Hidrojen (H): 1, Karbon (C): 6, Oksijen (O): 8.", true},
        {"Atmosferde en çok hangi gaz bulunur?", "Dünya atmosferinin yaklaşık %78'i Azot (N₂), %21'i ise Oksijen (O₂) gazından oluşur.", true},
        {"Maddenin temel halleri nelerdir?", "Katı, sıvı, gaz ve yüksek enerjili iyonize gaz olan plazma halleridir.", true},
        {"Buharlaşma ve yoğuşma nedir?", "Sıvının ısı alarak gaza geçmesine buharlaşma, gazın ısı vererek sıvıya dönmesine yoğuşma denir.", true},
        {"Suyun kaynama ve donma noktası kaçtır?", "Deniz seviyesinde saf su 0°C'de donar ve 100°C'de kaynar.", true},
        {"Evrenin temel fiziksel kuvvetleri nelerdir?", "Kütleçekim kuvveti, elektromanyetik kuvvet, güçlü nükleer kuvvet ve zayıf nükleer kuvvettir.", true},
        {"Kara delik nedir?", "Kütleçekimi o kadar güçlü olan kozmik bir bölgedir ki ışık dahil hiçbir şey olay ufkundan kaçamaz.", true},
        {"Klorofil ne işe yarar?", "Bitkilere yeşil rengini veren klorofil, fotosentez için güneş ışığını soğurur.", true},
        {"Kanın oksijen taşıyan hücresi hangisidir?", "Alyuvarlar (eritrositler), içerdikleri hemoglobin sayesinde akciğerlerden dokulara oksijen taşır.", true},
        {"Termodinamiğin birinci yasası nedir?", "Enerji yoktan var edilemez ve yok edilemez; yalnızca bir biçimden diğerine dönüşür (enerjinin korunumu).", true},
        {"Termodinamiğin ikinci yasası nedir?", "Kapalı bir sistemde düzensizlik (entropi) zamanla artma eğilimindedir ve ısı kendiliğinden sıcaktan soğuğa akar.", true},
        {"Frekans birimi nedir?", "Frekans birimi Hertz (Hz) olup saniyedeki titreşim sayısını ifade eder.", true},
        {"What is photosynthesis?", "Photosynthesis is the process by which plants convert sunlight, water, and CO₂ into glucose and oxygen.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_aicode_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"Lityx nedir?", "Lityx, Rust ön ucu ve C++/LLVM arka ucuyla yüksek performanslı yerel makine kodu (.lx) ve yerel yapay zeka (.lai) üreten sistem dilidir.", false},
        {"Lityx dosyası nasıl çalıştırılır?", "Terminalde `lx run dosya.lx` komutuyla çalıştırılır, `lx build dosya.lx` ile yerel çalıştırılabilir dosya üretilir.", false},
        {"Algoritma nedir?", "Belirli bir problemi çözmek için adım adım tanımlanan sonlu ve açık kurallar dizisidir.", false},
        {"Big-O notasyonu ne işe yarar?", "Bir algoritmanın girdi boyutu (n) büyüdükçe zaman veya bellek kullanımının nasıl arttığını ifade eder.", false},
        {"Binary Search karmaşıklığı nedir?", "Sıralı dizilerde çalışan ikili arama algoritmasının zaman karmaşıklığı O(log n)'dir.", false},
        {"Stack ve Queue arasındaki fark nedir?", "Stack (yığın) LIFO (son giren ilk çıkar), Queue (kuyruk) ise FIFO (ilk giren ilk çıkar) mantığıyla çalışır.", false},
        {"Hash Table nedir?", "Anahtar-değer çiftlerini hash fonksiyonu ile ortalama O(1) sürede arayıp ekleyen veri yapısıdır.", false},
        {"Pointer (işaretçi) nedir?", "Bellekte başka bir değişkenin veya veri bloğunun bellek adresini tutan değişkendir.", false},
        {"SQL'de SELECT ve WHERE ne işe yarar?", "SELECT tablodan sütun seçer, WHERE ise belirtilen koşula göre satırları filtreler.", false},

        // Deep programming & CS
        {"Lityx'te değişken nasıl tanımlanır?", "Sabit bağlama için `let x = 10`, değiştirilebilir değişken için `var x = 10` kullanılır.", true},
        {"Lityx'te unsafe bloğu ne zaman gerekir?", "Ham işaretçi (raw pointer) çözme veya satır içi assembly (`asm`) kullanırken `unsafe { ... }` bloğu gerekir.", true},
        {"Rust'ta Ownership (Sahiplik) kuralı nedir?", "Her değerin tek bir sahibi vardır; sahibi kapsam dışına çıktığında bellek otomatik ve güvenli biçimde serbest bırakılır.", true},
        {"C++ RAII kavramı nedir?", "Kaynak ediniminin nesne inşasıyla, serbest bırakılmasının ise yıkıcıyla (destructor) otomatik yönetilmesi ilkesidir.", true},
        {"MergeSort ve QuickSort karmaşıklığı nedir?", "MergeSort her durumda O(n log n) zaman karmaşıklığına sahiptir; QuickSort ortalama O(n log n) ve en kötü O(n²) çalışır.", true},
        {"BFS ve DFS arasındaki fark nedir?", "BFS grafı seviye seviye kuyrukla tarar; DFS ise bir dalın sonuna kadar yığın veya özyineleme ile iner.", true},
        {"Özyineleme (Recursion) nedir?", "Bir fonksiyonun problemi daha küçük alt problemlere bölerek kendisini çağırması tekniğidir; mutlaka durma koşulu (base case) içermelidir.", true},
        {"API ve REST nedir?", "API yazılımların birbiriyle iletişim kurduğu arayüzdür; REST ise HTTP metotları (GET, POST, PUT, DELETE) kullanan mimari stildir.", true},
        {"Git commit ve branch ne işe yarar?", "Commit değişiklikleri anlık kayıt olarak saklar; branch ise ana koddan bağımsız geliştirme dalı oluşturur.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_ailogic_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"Boole mantığında VE (AND) kapısı nasıl çalışır?", "VE (AND) kapısı yalnızca tüm girişler doğru (1) olduğunda 1 (doğru) sonucunu üretir.", false},
        {"Boole mantığında VEYA (OR) kapısı nasıl çalışır?", "VEYA (OR) kapısı girişlerden en az biri 1 (doğru) ise 1 sonucunu üretir.", false},
        {"XOR kapısı ne zaman doğru olur?", "XOR (özel veya) kapısı iki giriş birbirinden farklı olduğunda 1, aynı olduğunda 0 verir.", false},
        {"Tüm insanlar ölümlüdür, Sokrates insandır. Sonuç nedir?", "Tümdengelim kuralına göre Sokrates ölümlüdür.", false},
        {"2, 4, 8, 16 sayı dizisinde sıradaki sayı kaçtır?", "Her terim 2 ile çarpıldığı için sıradaki sayı 32'dir.", false},
        {"1, 4, 9, 16, 25 dizisinde sıradaki sayı nedir?", "Bunlar tam kare sayılardır (1², 2², 3², 4², 5²); sıradaki terim 6² = 36'dır.", true},
        {"De Morgan kuralları nelerdir?", "not(A ve B) = (not A) veya (not B); not(A veya B) = (not A) ve (not B) şeklindedir.", true},
        {"Tümevarım ile tümdengelim farkı nedir?", "Tümdengelim genel kurallardan özel sonuca, tümevarım ise tekil gözlemlerden genel sonuca ulaşır.", true},
        {"A > B ve B > C ise A ile C ilişkisi nedir?", "Geçişlilik özelliği gereği A, C'den büyüktür (A > C).", true},
        {"Bir saat 3:00'ü gösterirken akrep ile yelkovan arasındaki açı kaç derecedir?", "Saat 3:00'te akrep 3'ü, yelkovan 12'yi gösterir ve aralarındaki dar açı tam 90 derecedir.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_aiturkce_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"'de/da' eki ne zaman ayrı yazılır?", "Bağlaç olan 'de/da' cümleden çıkarıldığında anlam bozulmuyorsa ayrı yazılır; bulunma durumu eki ise bitişik yazılır.", false},
        {"'Her şey' nasıl yazılır?", "'Şey' sözcüğü her zaman ayrı yazılır; bu nedenle doğrusu 'her şey'dir.", false},
        {"'Herkes' mi 'Herkez' mi doğrudur?", "Doğru yazımı 'herkes' şeklindedir, sonunda 's' harfi bulunur.", false},
        {"'Yalnız' ve 'Yanlış' kelimeleri nasıl yazılır?", "Kökü 'yalın' olduğu için 'yalnız', kökü 'yanıl-' olduğu için 'yanlış' şeklinde yazılır.", false},
        {"Türkçede büyük ünlü uyumu nedir?", "Bir kelimenin ilk hecesindeki ünlü kalınsa (a, ı, o, u) sonraki heceler de kalın, inceyse (e, i, ö, ü) sonrakiler de ince olmalıdır.", false},
        {"Ünsüz yumuşaması nedir?", "Sert ünsüzle (p, ç, t, k) biten sözcüklere ünlüyle başlayan ek gelince bu seslerin b, c, d, ğ/g'ye dönüşmesidir (örnek: kitap -> kitabı).", true},
        {"'Damlaya damlaya göl olur' atasözünün anlamı nedir?", "Küçük birikimler veya önemsiz görünen çabalar zamanla birleşerek büyük sonuçlar doğurur.", true},
        {"'Ayağını yorganına göre uzat' ne demektir?", "Harcamalarını gelirine ve imkanlarına göre planla anlamında kullanılan bir atasözüdür.", true},
        {"Soru eki 'mı/mi/mu/mü' nasıl yazılır?", "Soru eki kendisinden önceki sözcükten daima ayrı yazılır ve kendisinden sonra gelen eklerle bitişir (örnek: gelecek misin?).", true},
        {"Türkçede 8 ünlü harf hangileridir?", "Kalın ünlüler: a, ı, o, u. İnce ünlüler: e, i, ö, ü.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_aihistory_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"Türkiye Cumhuriyeti ne zaman ilan edildi?", "Türkiye Cumhuriyeti, Mustafa Kemal Atatürk'ün önderliğinde 29 Ekim 1923 tarihinde ilan edildi.", false},
        {"İstanbul ne zaman ve kim tarafından fethedildi?", "İstanbul, 29 Mayıs 1453 tarihinde Fatih Sultan Mehmet tarafından fethedildi.", false},
        {"Kurtuluş Savaşı ne zaman başladı?", "Mustafa Kemal Paşa'nın 19 Mayıs 1919'da Samsun'a çıkmasıyla Kurtuluş Savaşı fiilen başlamıştır.", false},
        {"Yazıyı ilk kim icat etti?", "Tarihte bilinen ilk yazı sistemi (çivi yazısı), M.Ö. 3200 civarında Sümerler tarafından icat edilmiştir.", false},
        {"Malazgirt Meydan Muharebesi ne zaman oldu?", "1071 yılında Büyük Selçuklu Sultanı Alparslan komutasındaki ordu Malazgirt zaferini kazanarak Anadolu'nun kapılarını Türklere açmıştır.", false},
        {"TBMM ne zaman açıldı?", "Türkiye Büyük Millet Meclisi 23 Nisan 1920 tarihinde Ankara'da açıldı.", true},
        {"Matbaayı Avrupa'da kim geliştirdi?", "Johannes Gutenberg 1440'lı yıllarda hareketli metal harfli matbaayı geliştirerek bilginin yayılmasını hızlandırdı.", true},
        {"Sanayi Devrimi nerede başladı?", "Sanayi Devrimi 18. yüzyılın ikinci yarısında buhar makinesinin kullanımıyla İngiltere'de başladı.", true},
        {"Rönesans ne demektir?", "15-16. yüzyıllarda İtalya'dan başlayarak Avrupa'da bilim, sanat ve düşüncede yaşanan yeniden doğuş dönemidir.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_aigeo_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"Türkiye'nin başkenti neresidir?", "Türkiye Cumhuriyeti'nin başkenti Ankara'dır.", false},
        {"Türkiye'nin kaç coğrafi bölgesi vardır?", "Türkiye'nin 7 coğrafi bölgesi vardır: Marmara, Ege, Akdeniz, İç Anadolu, Karadeniz, Doğu Anadolu ve Güneydoğu Anadolu.", false},
        {"Türkiye'nin en yüksek dağı hangisidir?", "5.137 metre yüksekliğiyle Ağrı Dağı Türkiye'nin en yüksek dağıdır.", false},
        {"Türkiye'nin en büyük gölü hangisidir?", "Van Gölü Türkiye'nin en büyük gölüdür.", false},
        {"Dünyadaki 7 kıta hangileridir?", "Asya, Afrika, Kuzey Amerika, Güney Amerika, Antarktika, Avrupa ve Okyanusya (Avustralya).", false},
        {"Dünyanın en büyük okyanusu hangisidir?", "Pasifik (Büyük) Okyanusu dünyanın en büyük ve en derin okyanusudur.", true},
        {"Almanya, Fransa, İngiltere ve İtalya'nın başkentleri nelerdir?", "Almanya: Berlin, Fransa: Paris, İngiltere: Londra, İtalya: Roma.", true},
        {"Japonya, İspanya ve Azerbaycan'ın başkentleri nelerdir?", "Japonya: Tokyo, İspanya: Madrid, Azerbaycan: Bakü.", true},
        {"Ekvator nedir?", "Dünya'yı Kuzey ve Güney Yarım Küre olarak iki eşit parçaya bölen hayali en büyük paralel dairesidir (0° enlem).", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_aicompute_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"CPU ve GPU arasındaki fark nedir?", "CPU az sayıda güçlü çekirdekle karmaşık mantıksal işleri yürütür; GPU ise binlerce paralel çekirdekle grafik ve matris işlemlerini hızlandırır.", false},
        {"RAM ve SSD arasındaki fark nedir?", "RAM geçici ve çok hızlı çalışma belleğidir; SSD ise elektrik kesilse bile verileri kalıcı saklayan hızlı depolama birimidir.", false},
        {"AVX2 nedir?", "Modern x86-64 işlemcilerde tek komutla 256-bit veriyi (örneğin 8 adet float) paralel işleyen SIMD vektör komut setidir.", false},
        {"LLVM nedir?", "Farklı programlama dilleri için ortak ara temsil (IR) üzerinden yüksek düzeyde optimizasyon ve yerel makine kodu üreten modüler derleyici altyapısıdır.", false},
        {"İşletim sisteminin görevi nedir?", "Donanım kaynaklarını (CPU, bellek, disk, ağ) yönetmek ve uygulamalar için güvenli çalışma ortamı sağlamaktır.", false},
        {"Thread ve Process farkı nedir?", "Process bağımsız bellek alanına sahip çalışan programdır; Thread ise aynı process içindeki belleği paylaşan hafif yürütme birimidir.", true},
        {"TCP ve UDP protokolleri farkı nedir?", "TCP veri teslimatını doğrulayan güvenilir bağlantı protokolüdür; UDP ise daha hızlı ama doğrulamasız veri aktarımı sağlar.", true},
        {"HTTP ve HTTPS arasındaki fark nedir?", "HTTPS, HTTP protokolünün TLS/SSL şifrelemesiyle güvenli hale getirilmiş biçimidir.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_aihealth_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"D vitamini hangi kaynaktan alınır?", "D vitamini başlıca güneş ışığının deriye temasıyla vücutta sentezlenir; ayrıca yağlı balıklar ve yumurtada bulunur.", false},
        {"C vitamini hangi besinlerde bulunur?", "Portakal, limon, mandalina, kivi, yeşil biber ve çilek gibi taze meyve ve sebzelerde bolca bulunur.", false},
        {"Yetişkin bir insan kalbi günde yaklaşık kaç kez atar?", "Sağlıklı bir yetişkin kalbi dakikada 60-100 kez, günde ise yaklaşık 100.000 kez atar.", false},
        {"Bağışıklık sistemini desteklemek için neler önemlidir?", "Dengeli beslenme, yeterli uyku, düzenli egzersiz, su tüketimi ve stres yönetimi bağışıklık için temeldir.", true},
        {"İnsan vücudundaki en büyük organ hangisidir?", "Deri, hem yüzey alanı hem de ağırlık bakımından insan vücudundaki en büyük organdır.", true},
        {"Böbreklerin temel görevi nedir?", "Kanı süzerek zararlı atıkları ve fazla suyu idrar yoluyla vücuttan uzaklaştırmaktır.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_aiecon_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"Enflasyon nedir?", "Mal ve hizmetlerin genel fiyat düzeyinin zaman içinde sürekli artması ve paranın alım gücünün düşmesidir.", false},
        {"Arz ve talep yasası nasıl işler?", "Bir ürüne talep artıp arz sabit kalırsa fiyat yükselir; arz talepten fazla olursa fiyat düşme eğilimi gösterir.", false},
        {"Basit faiz ve bileşik faiz farkı nedir?", "Basit faiz yalnızca anapara üzerinden hesaplanır; bileşik faiz ise biriken faizin de üzerine yeniden faiz işletilmesiyle büyür.", false},
        {"GSYİH (Gayri Safi Yurtiçi Hasıla) nedir?", "Bir ülke sınırları içinde belirli bir dönemde üretilen tüm nihai mal ve hizmetlerin toplam piyasa değeridir.", true},
        {"Bütçe yaparken temel kural nedir?", "Gelirlerden zorunlu giderler ve tasarruf payı ayrılarak harcamaların geliri aşmamasını sağlamaktır.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const KnowledgePair* get_aichat_pairs(size_t& out_count) {
    static const KnowledgePair pairs[] = {
        {"Merhaba", "Merhaba! Size nasıl yardımcı olabilirim?", false},
        {"Selam", "Selam! Bugün hangi konuda yardımcı olabilirim?", false},
        {"Nasılsın?", "Teşekkür ederim, çok iyiyim ve size yardım etmeye hazırım. Siz nasılsınız?", false},
        {"Teşekkür ederim", "Rica ederim! Başka bir sorunuz olursa her zaman sorabilirsiniz.", false},
        {"Görüşürüz", "Görüşmek üzere, iyi günler dilerim!", false},
        {"Günaydın", "Günaydın! Harika ve verimli bir gün dilerim. Nasıl yardımcı olabilirim?", true},
        {"İyi akşamlar", "İyi akşamlar! Size nasıl yardımcı olabilirim?", true},
        {"Sen kimsin?", "Ben Lityx Neural Engine ile eğitilmiş yerel bir yapay zeka asistanıyım.", true},
        {"Ne yapabilirsin?", "Öğrendiğim veri setleri ve entegre Lityx bilgi kütüphaneleri doğrultusunda sorularınızı yanıtlayabilir, açıklamalar ve örnekler sunabilirim.", true},
    };
    out_count = sizeof(pairs) / sizeof(pairs[0]);
    return pairs;
}

inline const std::vector<KnowledgePackMeta>& list_knowledge_packs() {
    static const std::vector<KnowledgePackMeta> metas = []() {
        size_t c = 0;
        auto count_std = [&](const KnowledgePair* ptr, size_t n) {
            size_t s = 0;
            for (size_t i = 0; i < n; ++i) if (!ptr[i].deep_only) ++s;
            return s;
        };
        std::vector<KnowledgePackMeta> v;
        auto add = [&](const char* name, const char* title, const char* desc, const KnowledgePair* (*fn)(size_t&)) {
            const KnowledgePair* p = fn(c);
            v.push_back({name, title, desc, count_std(p, c), c});
        };
        add("aimath", "Lityx Math Pack", "Aritmetik, cebir, geometri, yüzdeler, trigonometri ve analiz", get_aimath_pairs);
        add("ailang", "Lityx Polyglot Pack", "Türkçe, İngilizce, Almanca, Fransızca, İspanyolca, İtalyanca, Rusça, Arapça, Japonca, Korece", get_ailang_pairs);
        add("aiscience", "Lityx Science Pack", "Fizik, kimya, biyoloji, astronomi ve temel doğa yasaları", get_aiscience_pairs);
        add("aicode", "Lityx Code Pack", "Lityx, Rust, C++, Python, SQL, veri yapıları ve algoritmalar", get_aicode_pairs);
        add("ailogic", "Lityx Logic Pack", "Boole mantığı, tümdengelim ve örüntü akıl yürütme", get_ailogic_pairs);
        add("aiturkce", "Lityx Turkish Pack", "Türkçe yazım kuralları, dil bilgisi, deyimler ve atasözleri", get_aiturkce_pairs);
        add("aihistory", "Lityx History Pack", "Türk tarihi, Cumhuriyet tarihi, Anadolu ve dünya tarihi", get_aihistory_pairs);
        add("aigeo", "Lityx Geography Pack", "Türkiye coğrafyası, kıtalar, okyanuslar ve başkentler", get_aigeo_pairs);
        add("aicompute", "Lityx Compute Pack", "CPU/GPU, bellek, işletim sistemleri, LLVM ve ağ protokolleri", get_aicompute_pairs);
        add("aihealth", "Lityx Health Pack", "İnsan anatomisi, vitaminler, beslenme ve temel sağlık", get_aihealth_pairs);
        add("aiecon", "Lityx Economics Pack", "Enflasyon, arz-talep, faiz, GSYİH ve finansal okuryazarlık", get_aiecon_pairs);
        add("aichat", "Lityx Chat Pack", "Doğal selamlaşma, sohbet akışı ve yardımcı asistan yanıtları", get_aichat_pairs);
        return v;
    }();
    return metas;
}

inline bool is_valid_knowledge_pack(const std::string& raw_name) {
    std::string norm = normalize_pack_name(raw_name);
    if (norm == "aiall") return true;
    for (const auto& m : list_knowledge_packs()) {
        if (norm == m.name) return true;
    }
    return false;
}

inline void append_knowledge_pack_examples(
    const std::string& raw_name,
    bool deep,
    std::vector<std::pair<std::string, std::string>>& out_pairs
) {
    std::string norm = normalize_pack_name(raw_name);
    if (norm == "aiall") {
        for (const auto& m : list_knowledge_packs()) {
            if (normalize_pack_name(m.name) == "aiall") continue;
            append_knowledge_pack_examples(m.name, deep, out_pairs);
        }
        return;
    }

    size_t n = 0;
    const KnowledgePair* ptr = nullptr;
    if (norm == "aimath") ptr = get_aimath_pairs(n);
    else if (norm == "ailang") ptr = get_ailang_pairs(n);
    else if (norm == "aiscience") ptr = get_aiscience_pairs(n);
    else if (norm == "aicode") ptr = get_aicode_pairs(n);
    else if (norm == "ailogic") ptr = get_ailogic_pairs(n);
    else if (norm == "aiturkce") ptr = get_aiturkce_pairs(n);
    else if (norm == "aihistory") ptr = get_aihistory_pairs(n);
    else if (norm == "aigeo") ptr = get_aigeo_pairs(n);
    else if (norm == "aicompute") ptr = get_aicompute_pairs(n);
    else if (norm == "aihealth") ptr = get_aihealth_pairs(n);
    else if (norm == "aiecon") ptr = get_aiecon_pairs(n);
    else if (norm == "aichat") ptr = get_aichat_pairs(n);

    if (!ptr) return;
    for (size_t i = 0; i < n; ++i) {
        if (!deep && ptr[i].deep_only) continue;
        out_pairs.emplace_back(ptr[i].prompt, ptr[i].response);
    }
}

} // namespace lityx::ai

#endif // LITYX_KNOWLEDGE_PACKS_HPP
